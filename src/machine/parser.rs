//! The recursive-descent parser for `.machine` files.
//!
//! Hand-written, like the lexer: zero dependencies (`ROADMAP.md` §0), and a
//! generator would not produce the error messages §5 demands anyway.
//!
//! # Shape of the grammar
//!
//! A file is a flat list of statements, and so is every block. Each statement
//! begins with a word that says what it is, which is what keeps the graph
//! scannable and what makes a wrong word a one-line diagnostic:
//!
//! ```text
//! unit      := stmt* EOF
//! stmt      := machine | param | osc | space | object | map | wire
//!            | threading | quantum | include | template | instance | for
//!            | drop | replace                -- drop, replace: machine body only
//! machine   := "machine" STRING ("extends" STRING)? block
//! param     := "param" name ("=" expr)?
//! osc       := "osc" name "=" expr freq-unit
//! space     := "space" name props
//! object    := "object" name STRING props?
//! map       := "map" name expr "size" expr "=" expr props?
//! wire      := "wire" path "->" path props?
//! threading := "threading" ("deterministic" | "parallel")
//! quantum   := "quantum" "=" expr           -- a duration: `20us`
//! include   := "include" STRING
//! template  := "template" name ("(" param-list ")")? block
//! instance  := "instance" name "=" name ("(" arg-list ")")?
//! for       := "for" name "in" expr (".." | "..=") expr block
//! drop      := "drop" "object" path
//! replace   := "replace" "object" path STRING props?
//! props     := "{" (key "=" expr ","?)* "}"
//! key       := name ("-" DIGITS)*          -- parts must touch
//! expr      := additive
//! additive  := multiplicative (("+"|"-") multiplicative)*
//! multiplicative := unary (("*"|"/"|"%") unary)*
//! unary     := "-" unary | primary
//! primary   := NUMBER | STRING | "true" | "false" | path | call
//!            | "(" expr ")" | "[" expr,* "]" | props
//! call      := path "(" expr,* ")"          -- "(" must touch the path
//! path      := name ("." name)*
//! name      := (IDENT | "$" IDENT | "$" "{" expr "}")+   -- parts must touch
//! ```
//!
//! # Decisions §5 does not make for us
//!
//! * **Separators are optional.** `{ width = 16, unassigned = open-bus }` and a
//!   comma-less multi-line block are both in §5, so commas are permitted and
//!   never required. Newlines are not tokens; instead no expression can extend
//!   past its line by accident, because a call's `(` must touch its callee and
//!   there is no juxtaposition operator.
//! * **`instance`** is this parser's spelling of "instantiate a template". §5
//!   requires templates "instantiated N times" but shows no syntax; a named
//!   instantiation is chosen because a template declares several objects and
//!   the instance name is the natural namespace for them.
//! * **`drop` and `replace` say `object`.** `drop object atecc` rather than
//!   `drop atecc`, so the statement reads the same way the declaration it
//!   undoes does, and so a later `drop wire …` has somewhere to go. Both are
//!   legal only directly inside a `machine` block: they edit what the
//!   machine's base declared, and inside a `template` or a `for` they would
//!   edit a different set of declarations on every expansion.
//! * **One error, then stop.** No resynchronisation: a recovering parser
//!   invents cascades, and §5 asks for a message a person can act on.
//!
//! # Robustness
//!
//! Nesting is capped at [`MAX_DEPTH`], which bounds both parser recursion and
//! the recursion in dropping the tree, so no input — truncated, adversarial, or
//! merely enthusiastic — can overflow the stack. Nothing here indexes, slices
//! or does unchecked arithmetic on untrusted values.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::machine::ast::{
    Arg, BinOp, DropStmt, Expr, ForStmt, FreqUnit, IncludeStmt, InstanceStmt, MachineDecl, MapStmt,
    Name, NamePart, ObjectDecl, OscDecl, ParamDecl, Path, Property, QuantumStmt, ReplaceStmt,
    SourceUnit, SpaceDecl, Stmt, TemplateDecl, TemplateParam, ThreadingStmt, UnOp, WireStmt,
};
use crate::machine::diag::Diagnostic;
use crate::machine::lexer::{Token, TokenKind, tokenize};
use crate::machine::span::{SourceFile, Span, Spanned};

/// How deeply blocks and expressions may nest.
///
/// A machine description does not legitimately nest anywhere near this far; the
/// limit exists so that `((((((…))))))` is an error message rather than a stack
/// overflow. It bounds tree depth, so dropping the result is bounded too.
pub const MAX_DEPTH: u32 = 64;

/// Every word that starts a statement, in the order the error message lists
/// them.
const STATEMENT_KEYWORDS: &[&str] = &[
    "machine",
    "param",
    "osc",
    "space",
    "object",
    "map",
    "wire",
    "threading",
    "quantum",
    "include",
    "template",
    "instance",
    "for",
    "drop",
    "replace",
];

/// Parse a whole file into an AST.
///
/// The file is not read from disk — `no_std` has no filesystem and the include
/// search path belongs to the caller (`ROADMAP.md` §5). Returns the first
/// error; see [`Diagnostic::render`](crate::machine::diag::Diagnostic::render)
/// for turning it into something a person can read.
pub fn parse(src: &SourceFile<'_>) -> Result<SourceUnit, Diagnostic> {
    let tokens = tokenize(src)?;
    let eof = Token {
        kind: TokenKind::Eof,
        span: Span::at(tokens.last().map_or(0, |t| t.span.end)),
    };
    Parser {
        text: src.text(),
        tokens,
        eof,
        pos: 0,
        depth: 0,
    }
    .unit()
}

/// Where a statement appears, which decides whether `machine` is legal there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Scope {
    /// Top level of a file.
    File,
    /// Directly inside a `machine` body, where `drop` and `replace` are legal.
    Machine,
    /// Inside a `template` or `for` body.
    Block,
}

struct Parser<'a> {
    text: &'a str,
    tokens: Vec<Token>,
    /// Returned by [`Parser::cur`] past the end of the stream. The lexer always
    /// emits an `Eof` token and `advance` stops on it, so this is unreachable —
    /// it exists so that the parser contains no indexing operation at all, and
    /// therefore no way for a bug to become a panic on user input.
    eof: Token,
    pos: usize,
    depth: u32,
}

impl Parser<'_> {
    /// The current token.
    fn cur(&self) -> &Token {
        self.tokens.get(self.pos).unwrap_or(&self.eof)
    }

    fn span(&self) -> Span {
        self.cur().span
    }

    fn advance(&mut self) -> Token {
        let tok = self.cur().clone();
        if !matches!(tok.kind, TokenKind::Eof) {
            self.pos += 1;
        }
        tok
    }

    /// Whether the current token is of this kind, ignoring any payload.
    fn at(&self, kind: &TokenKind) -> bool {
        ::core::mem::discriminant(&self.cur().kind) == ::core::mem::discriminant(kind)
    }

    fn eat(&mut self, kind: &TokenKind) -> bool {
        if self.at(kind) {
            self.advance();
            true
        } else {
            false
        }
    }

    /// The current token's text, if it is an identifier.
    fn ident_text(&self) -> Option<&str> {
        match &self.cur().kind {
            TokenKind::Ident(text) => Some(text),
            _ => None,
        }
    }

    fn at_ident(&self, word: &str) -> bool {
        self.ident_text() == Some(word)
    }

    /// `expected X, found Y` at the current token.
    fn expected(&self, what: &str) -> Diagnostic {
        Diagnostic::new(
            self.span(),
            format!("expected {what}, found {}", self.cur().kind.describe()),
        )
    }

    fn expect(&mut self, kind: &TokenKind, what: &str) -> Result<Token, Diagnostic> {
        if self.at(kind) {
            Ok(self.advance())
        } else {
            Err(self.expected(what))
        }
    }

    /// Consume a contextual keyword such as `size` or `in`.
    fn expect_keyword(&mut self, word: &str) -> Result<Token, Diagnostic> {
        if self.at_ident(word) {
            Ok(self.advance())
        } else {
            Err(self.expected(&format!("`{word}`")))
        }
    }

    fn expect_string(&mut self, what: &str) -> Result<Spanned<String>, Diagnostic> {
        match &self.cur().kind {
            TokenKind::Str(text) => {
                let value = text.clone();
                let tok = self.advance();
                Ok(Spanned::new(value, tok.span))
            }
            _ => Err(self.expected(what)),
        }
    }

    /// Enter one level of nesting.
    fn enter(&mut self, span: Span) -> Result<(), Diagnostic> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(Diagnostic::new(
                span,
                format!("nested more than {MAX_DEPTH} levels deep"),
            ));
        }
        Ok(())
    }

    fn leave(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    // ---- statements ------------------------------------------------------

    fn unit(mut self) -> Result<SourceUnit, Diagnostic> {
        let start = self.span().start;
        let mut stmts = Vec::new();
        while !self.at(&TokenKind::Eof) {
            stmts.push(self.stmt(Scope::File)?);
        }
        let end = self.span().end;
        Ok(SourceUnit {
            stmts,
            span: Span::new(start, end),
        })
    }

    /// A `{ … }` body of statements. `open` is the brace's span, so that an
    /// unclosed block can point at it.
    fn block(&mut self, open: Span) -> Result<Vec<Stmt>, Diagnostic> {
        self.block_in(open, Scope::Block)
    }

    /// [`Parser::block`], with the statements in it parsed as `scope`.
    fn block_in(&mut self, open: Span, scope: Scope) -> Result<Vec<Stmt>, Diagnostic> {
        self.enter(open)?;
        let mut stmts = Vec::new();
        loop {
            if self.eat(&TokenKind::RBrace) {
                self.leave();
                return Ok(stmts);
            }
            if self.at(&TokenKind::Eof) {
                return Err(self
                    .expected("`}`")
                    .with_note(open, "this `{` is never closed"));
            }
            stmts.push(self.stmt(scope)?);
        }
    }

    fn stmt(&mut self, scope: Scope) -> Result<Stmt, Diagnostic> {
        let Some(word) = self.ident_text() else {
            return Err(self.expected("a statement"));
        };
        let word = word.to_string();
        let start = self.span();

        match word.as_str() {
            "machine" if scope == Scope::File => self.machine_stmt(start),
            "machine" => Err(Diagnostic::new(
                start,
                "a `machine` block cannot be nested inside another block",
            )),
            "param" => self.param_stmt(start),
            "osc" => self.osc_stmt(start),
            "space" => self.space_stmt(start),
            "object" => self.object_stmt(start),
            "map" => self.map_stmt(start),
            "wire" => self.wire_stmt(start),
            "threading" => self.threading_stmt(start),
            "quantum" => self.quantum_stmt(start),
            "include" => self.include_stmt(start),
            "template" => self.template_stmt(start),
            "instance" => self.instance_stmt(start),
            "for" => self.for_stmt(start),
            "drop" | "replace" if scope == Scope::Machine => self.edit_stmt(start, &word),
            "drop" | "replace" => Err(Diagnostic::new(
                start,
                format!(
                    "`{word}` only appears directly inside a `machine` block: it edits what the \
                     machine's base declared"
                ),
            )),
            other => Err(Diagnostic::new(
                start,
                format!(
                    "unknown statement `{other}`; expected one of {}",
                    keyword_list()
                ),
            )),
        }
    }

    fn machine_stmt(&mut self, start: Span) -> Result<Stmt, Diagnostic> {
        self.advance();
        let name = self.expect_string("a quoted machine name")?;
        let base = if self.at_ident("extends") {
            self.advance();
            Some(self.expect_string("the quoted name of the machine this one extends")?)
        } else {
            None
        };
        let open = self.expect(&TokenKind::LBrace, "`{`")?.span;
        let body = self.block_in(open, Scope::Machine)?;
        Ok(Stmt::Machine(MachineDecl {
            name,
            base,
            body,
            span: start.join(self.prev_span()),
        }))
    }

    /// `drop object atecc`, or `replace object oled "class" { … }`.
    fn edit_stmt(&mut self, start: Span, word: &str) -> Result<Stmt, Diagnostic> {
        self.advance();
        if !self.at_ident("object") {
            return Err(self.expected(&format!(
                "`object`, as in `{word} object <name>`: an object is what a machine can drop \
                 or replace"
            )));
        }
        self.advance();
        let target = self.path()?;
        if word == "drop" {
            return Ok(Stmt::Drop(DropStmt {
                target,
                span: start.join(self.prev_span()),
            }));
        }
        let class = self.expect_string("the replacement's quoted device class")?;
        let props = if self.at(&TokenKind::LBrace) {
            let open = self.advance().span;
            self.props(open)?
        } else {
            Vec::new()
        };
        Ok(Stmt::Replace(ReplaceStmt {
            target,
            class,
            props,
            span: start.join(self.prev_span()),
        }))
    }

    fn param_stmt(&mut self, start: Span) -> Result<Stmt, Diagnostic> {
        self.advance();
        let name = self.name()?;
        let default = if self.eat(&TokenKind::Eq) {
            Some(self.expr()?)
        } else {
            None
        };
        Ok(Stmt::Param(ParamDecl {
            name,
            default,
            span: start.join(self.prev_span()),
        }))
    }

    fn osc_stmt(&mut self, start: Span) -> Result<Stmt, Diagnostic> {
        self.advance();
        let name = self.name()?;
        self.expect(&TokenKind::Eq, "`=`")?;
        let freq = self.expr()?;
        let unit_tok = self.cur().clone();
        let unit = match self.ident_text().and_then(FreqUnit::from_spelling) {
            Some(unit) => {
                self.advance();
                Spanned::new(unit, unit_tok.span)
            }
            None => {
                return Err(self.expected("a frequency unit (`Hz`, `kHz`, `MHz` or `GHz`)"));
            }
        };
        Ok(Stmt::Osc(OscDecl {
            name,
            freq,
            unit,
            span: start.join(self.prev_span()),
        }))
    }

    fn space_stmt(&mut self, start: Span) -> Result<Stmt, Diagnostic> {
        self.advance();
        let name = self.name()?;
        let open = self.expect(&TokenKind::LBrace, "`{`")?.span;
        let props = self.props(open)?;
        Ok(Stmt::Space(SpaceDecl {
            name,
            props,
            span: start.join(self.prev_span()),
        }))
    }

    fn object_stmt(&mut self, start: Span) -> Result<Stmt, Diagnostic> {
        self.advance();
        let name = self.name()?;
        let class = self.expect_string("a quoted device class")?;
        // The block is optional: a device with no properties is legitimate.
        let props = if self.at(&TokenKind::LBrace) {
            let open = self.advance().span;
            self.props(open)?
        } else {
            Vec::new()
        };
        Ok(Stmt::Object(ObjectDecl {
            name,
            class,
            props,
            span: start.join(self.prev_span()),
        }))
    }

    fn map_stmt(&mut self, start: Span) -> Result<Stmt, Diagnostic> {
        self.advance();
        let space = self.name()?;
        let base = self.expr()?;
        self.expect_keyword("size")?;
        let size = self.expr()?;
        self.expect(&TokenKind::Eq, "`=`")?;
        let target = self.expr()?;
        // An optional trailing block carries per-mapping attributes such as
        // priority and endianness (§4.1). Nothing consumes them yet.
        let props = if self.at(&TokenKind::LBrace) {
            let open = self.advance().span;
            self.props(open)?
        } else {
            Vec::new()
        };
        Ok(Stmt::Map(MapStmt {
            space,
            base,
            size,
            target,
            props,
            span: start.join(self.prev_span()),
        }))
    }

    fn wire_stmt(&mut self, start: Span) -> Result<Stmt, Diagnostic> {
        self.advance();
        let from = self.path()?;
        self.expect(&TokenKind::Arrow, "`->`")?;
        let to = self.path()?;
        // An optional trailing block carries attributes of the **net** — the
        // pull resistor, today — as distinct from attributes of either pin.
        let props = if self.at(&TokenKind::LBrace) {
            let open = self.advance().span;
            self.props(open)?
        } else {
            Vec::new()
        };
        Ok(Stmt::Wire(WireStmt {
            from,
            to,
            props,
            span: start.join(self.prev_span()),
        }))
    }

    /// `threading parallel` — a bare word, deliberately not an expression.
    ///
    /// No worker count and no arithmetic: how many host threads to spend on a
    /// board is a property of the *run* and stays on the command line. What a
    /// board may say is which of §4.2's modes its own hardware is, and that is
    /// a closed set of words the resolver checks.
    fn threading_stmt(&mut self, start: Span) -> Result<Stmt, Diagnostic> {
        self.advance();
        let span = self.span();
        let Some(mode) = self.ident_text() else {
            return Err(self.expected("`deterministic` or `parallel`"));
        };
        let mode = Spanned::new(mode.to_string(), span);
        self.advance();
        Ok(Stmt::Threading(ThreadingStmt {
            mode,
            span: start.join(self.prev_span()),
        }))
    }

    /// `quantum = 20us` — an expression, which the resolver requires to be
    /// a duration, so that a parameter can carry it.
    fn quantum_stmt(&mut self, start: Span) -> Result<Stmt, Diagnostic> {
        self.advance();
        self.expect(&TokenKind::Eq, "`=`")?;
        let value = self.expr()?;
        Ok(Stmt::Quantum(QuantumStmt {
            value,
            span: start.join(self.prev_span()),
        }))
    }

    fn include_stmt(&mut self, start: Span) -> Result<Stmt, Diagnostic> {
        self.advance();
        let path = self.expect_string("a quoted path")?;
        Ok(Stmt::Include(IncludeStmt {
            path,
            span: start.join(self.prev_span()),
        }))
    }

    fn template_stmt(&mut self, start: Span) -> Result<Stmt, Diagnostic> {
        self.advance();
        let name = self.name()?;
        let mut params = Vec::new();
        if self.eat(&TokenKind::LParen) {
            loop {
                if self.eat(&TokenKind::RParen) {
                    break;
                }
                let pname = self.name()?;
                let default = if self.eat(&TokenKind::Eq) {
                    Some(self.expr()?)
                } else {
                    None
                };
                let span = pname.span.join(self.prev_span());
                params.push(TemplateParam {
                    name: pname,
                    default,
                    span,
                });
                if !self.eat(&TokenKind::Comma) && !self.at(&TokenKind::RParen) {
                    return Err(self.expected("`,` or `)`"));
                }
            }
        }
        let open = self.expect(&TokenKind::LBrace, "`{`")?.span;
        let body = self.block(open)?;
        Ok(Stmt::Template(TemplateDecl {
            name,
            params,
            body,
            span: start.join(self.prev_span()),
        }))
    }

    fn instance_stmt(&mut self, start: Span) -> Result<Stmt, Diagnostic> {
        self.advance();
        let name = self.name()?;
        self.expect(&TokenKind::Eq, "`=`")?;
        let template = self.name()?;
        let mut args = Vec::new();
        if self.eat(&TokenKind::LParen) {
            loop {
                if self.eat(&TokenKind::RParen) {
                    break;
                }
                let arg_start = self.span();
                // `id = 0` binds a parameter; a bare expression is positional.
                let arg_name = if self.ident_text().is_some()
                    && matches!(self.peek_kind(1), Some(TokenKind::Eq))
                {
                    let n = self.name()?;
                    self.advance(); // `=`
                    Some(n)
                } else {
                    None
                };
                let value = self.expr()?;
                args.push(Arg {
                    name: arg_name,
                    value,
                    span: arg_start.join(self.prev_span()),
                });
                if !self.eat(&TokenKind::Comma) && !self.at(&TokenKind::RParen) {
                    return Err(self.expected("`,` or `)`"));
                }
            }
        }
        Ok(Stmt::Instance(InstanceStmt {
            name,
            template,
            args,
            span: start.join(self.prev_span()),
        }))
    }

    fn for_stmt(&mut self, start: Span) -> Result<Stmt, Diagnostic> {
        self.advance();
        let var = self.name()?;
        self.expect_keyword("in")?;
        let from = self.expr()?;
        let inclusive = if self.eat(&TokenKind::DotDotEq) {
            true
        } else {
            self.expect(&TokenKind::DotDot, "`..` or `..=`")?;
            false
        };
        let to = self.expr()?;
        let open = self.expect(&TokenKind::LBrace, "`{`")?.span;
        let body = self.block(open)?;
        Ok(Stmt::For(ForStmt {
            var,
            start: from,
            end: to,
            inclusive,
            body,
            span: start.join(self.prev_span()),
        }))
    }

    /// A `name = value` block, the opening brace already consumed.
    fn props(&mut self, open: Span) -> Result<Vec<Property>, Diagnostic> {
        self.enter(open)?;
        let mut props = Vec::new();
        loop {
            // Commas are separators, and optional; extra ones are harmless.
            while self.eat(&TokenKind::Comma) {}
            if self.eat(&TokenKind::RBrace) {
                self.leave();
                return Ok(props);
            }
            if self.at(&TokenKind::Eof) {
                return Err(self
                    .expected("`}`")
                    .with_note(open, "this `{` is never closed"));
            }
            if self.ident_text().is_none() && !self.at(&TokenKind::Dollar) {
                return Err(self.expected("a property name or `}`"));
            }
            let name = self.property_name()?;
            self.expect(&TokenKind::Eq, "`=`")?;
            let value = self.expr()?;
            let span = name.span.join(value.span());
            props.push(Property { name, value, span });
        }
    }

    /// Only a property key can absorb `-1` here. Even looking ahead for `=`
    /// in the lexer would change the meaning of `map mem 0 size n-1 = ram`.
    fn property_name(&mut self) -> Result<Name, Diagnostic> {
        let mut name = self.name()?;
        while self.at(&TokenKind::Minus) && self.span().start == name.span.end {
            let hyphen = self.advance().span;
            let span = self.span();
            // Recover the spelling from the source so `pin-01` and `pin-1`
            // remain distinct. Including the gap rejects `pin- 1` too.
            let Some(digits) = self
                .text
                .get(hyphen.end as usize..span.end as usize)
                .filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
            else {
                return Err(self.expected("digits directly after `-`"));
            };
            self.advance();
            if let Some(NamePart::Literal(text)) = name.parts.last_mut() {
                text.push('-');
                text.push_str(digits);
            } else {
                name.parts.push(NamePart::Literal(format!("-{digits}")));
            }
            name.span.end = span.end;
        }
        Ok(name)
    }

    // ---- names, paths, expressions ---------------------------------------

    /// The span of the token just consumed, for closing a statement's span.
    fn prev_span(&self) -> Span {
        match self.pos.checked_sub(1).and_then(|i| self.tokens.get(i)) {
            Some(tok) => tok.span,
            None => self.span(),
        }
    }

    fn peek_kind(&self, ahead: usize) -> Option<&TokenKind> {
        self.tokens.get(self.pos + ahead).map(|t| &t.kind)
    }

    /// A name, possibly with `$` substitutions. Parts must be adjacent in the
    /// source: `cpu$i` is one name, `cpu $i` is two things.
    fn name(&mut self) -> Result<Name, Diagnostic> {
        let start = self.span();
        let mut parts = Vec::new();
        let mut end = start.start;
        loop {
            let tok_span = self.span();
            if !parts.is_empty() && tok_span.start != end {
                break;
            }
            match self.cur().kind.clone() {
                TokenKind::Ident(text) => {
                    self.advance();
                    parts.push(NamePart::Literal(text));
                    end = tok_span.end;
                }
                TokenKind::Dollar => {
                    let dollar = self.advance().span;
                    if self.span().start != dollar.end {
                        return Err(self.expected("a name or `{` directly after `$`"));
                    }
                    match self.cur().kind.clone() {
                        TokenKind::Ident(text) => {
                            let span = self.advance().span;
                            parts.push(NamePart::Substitution(Expr::Path(Path {
                                segments: alloc::vec![Name {
                                    parts: alloc::vec![NamePart::Literal(text)],
                                    span,
                                }],
                                span,
                            })));
                            end = span.end;
                        }
                        TokenKind::LBrace => {
                            self.advance();
                            let expr = self.expr()?;
                            let close = self.expect(&TokenKind::RBrace, "`}`")?.span;
                            parts.push(NamePart::Substitution(expr));
                            end = close.end;
                        }
                        _ => return Err(self.expected("a name or `{` directly after `$`")),
                    }
                }
                _ => break,
            }
        }
        if parts.is_empty() {
            return Err(self.expected("a name"));
        }
        Ok(Name {
            parts,
            span: Span::new(start.start, end),
        })
    }

    fn path(&mut self) -> Result<Path, Diagnostic> {
        let first = self.name()?;
        let start = first.span;
        let mut segments = alloc::vec![first];
        let mut end = start.end;
        while self.at(&TokenKind::Dot) {
            self.advance();
            let seg = self.name()?;
            end = seg.span.end;
            segments.push(seg);
        }
        Ok(Path {
            segments,
            span: Span::new(start.start, end),
        })
    }

    fn expr(&mut self) -> Result<Expr, Diagnostic> {
        self.additive()
    }

    fn additive(&mut self) -> Result<Expr, Diagnostic> {
        let mut lhs = self.multiplicative()?;
        loop {
            let op = if self.at(&TokenKind::Plus) {
                BinOp::Add
            } else if self.at(&TokenKind::Minus) {
                BinOp::Sub
            } else {
                return Ok(lhs);
            };
            self.advance();
            let rhs = self.multiplicative()?;
            let span = lhs.span().join(rhs.span());
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
                span,
            };
        }
    }

    fn multiplicative(&mut self) -> Result<Expr, Diagnostic> {
        let mut lhs = self.unary()?;
        loop {
            let op = if self.at(&TokenKind::Star) {
                BinOp::Mul
            } else if self.at(&TokenKind::Slash) {
                BinOp::Div
            } else if self.at(&TokenKind::Percent) {
                BinOp::Rem
            } else {
                return Ok(lhs);
            };
            self.advance();
            let rhs = self.unary()?;
            let span = lhs.span().join(rhs.span());
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
                span,
            };
        }
    }

    /// The one place every expression nesting level passes through, and so the
    /// place the depth guard lives.
    fn unary(&mut self) -> Result<Expr, Diagnostic> {
        self.enter(self.span())?;
        let out = self.unary_inner();
        self.leave();
        out
    }

    fn unary_inner(&mut self) -> Result<Expr, Diagnostic> {
        if self.at(&TokenKind::Minus) {
            let op_span = self.advance().span;
            let operand = self.unary()?;
            let span = op_span.join(operand.span());
            return Ok(Expr::Unary {
                op: UnOp::Neg,
                operand: Box::new(operand),
                span,
            });
        }
        self.primary()
    }

    fn primary(&mut self) -> Result<Expr, Diagnostic> {
        let span = self.span();
        match self.cur().kind.clone() {
            TokenKind::Num(lit) => {
                self.advance();
                Ok(Expr::Num(Spanned::new(lit, span)))
            }
            TokenKind::Str(text) => {
                self.advance();
                Ok(Expr::Str(Spanned::new(text, span)))
            }
            TokenKind::LParen => {
                self.advance();
                let inner = self.expr()?;
                self.expect(&TokenKind::RParen, "`)`")?;
                Ok(inner)
            }
            TokenKind::LBracket => {
                self.advance();
                let mut items = Vec::new();
                loop {
                    while self.eat(&TokenKind::Comma) {}
                    if self.at(&TokenKind::RBracket) {
                        break;
                    }
                    if self.at(&TokenKind::Eof) {
                        return Err(self
                            .expected("`]`")
                            .with_note(span, "this `[` is never closed"));
                    }
                    items.push(self.expr()?);
                }
                let close = self.expect(&TokenKind::RBracket, "`]`")?.span;
                Ok(Expr::List {
                    items,
                    span: span.join(close),
                })
            }
            TokenKind::LBrace => {
                self.advance();
                let entries = self.props(span)?;
                Ok(Expr::Map {
                    entries,
                    span: span.join(self.prev_span()),
                })
            }
            TokenKind::Ident(word) if word == "true" || word == "false" => {
                // `true`/`false` are values, not names — but only when they
                // stand alone, so an object may still be called `true.thing`.
                if matches!(self.peek_kind(1), Some(TokenKind::Dot)) {
                    return self.path_or_call();
                }
                self.advance();
                Ok(Expr::Bool(Spanned::new(word == "true", span)))
            }
            TokenKind::Ident(_) | TokenKind::Dollar => self.path_or_call(),
            _ => Err(self.expected("a value")),
        }
    }

    fn path_or_call(&mut self) -> Result<Expr, Diagnostic> {
        let path = self.path()?;
        let start = path.span;
        // A call's parenthesis must touch its callee. That is what keeps
        // `clock = master` followed on the next line by `(something)` from
        // silently becoming a call, without making newlines significant.
        if self.at(&TokenKind::LParen) && self.span().start == path.span.end {
            let open = self.advance().span;
            let mut args = Vec::new();
            loop {
                while self.eat(&TokenKind::Comma) {}
                if self.at(&TokenKind::RParen) {
                    break;
                }
                if self.at(&TokenKind::Eof) {
                    return Err(self
                        .expected("`)`")
                        .with_note(open, "this `(` is never closed"));
                }
                args.push(self.expr()?);
            }
            let close = self.expect(&TokenKind::RParen, "`)`")?.span;
            return Ok(Expr::Call {
                callee: path,
                args,
                span: start.join(close),
            });
        }
        Ok(Expr::Path(path))
    }
}

/// The statement keywords, formatted for a diagnostic.
fn keyword_list() -> String {
    let mut out = String::new();
    for (i, word) in STATEMENT_KEYWORDS.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push('`');
        out.push_str(word);
        out.push('`');
    }
    out
}

#[cfg(test)]
mod tests;
