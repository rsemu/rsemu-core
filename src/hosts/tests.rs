use super::*;

const A: HostKind = HostKind::new("test.a");
const B: HostKind = HostKind::new("test.b");

#[derive(Debug, PartialEq, Eq)]
struct Thing(u32);

#[derive(Debug)]
struct Other;

#[test]
fn one_name_is_one_object_and_two_tables_share_nothing() {
    let left = HostObjects::new();
    let right = HostObjects::new();

    let a = left.open(A, "console", || Thing(1)).unwrap();
    let b = left.open(A, "console", || Thing(2)).unwrap();
    assert!(Arc::ptr_eq(&a, &b), "the same name is the same object");
    assert_eq!(*a, Thing(1), "and the second value was discarded");

    // The whole reason this type exists.
    let elsewhere = right.open(A, "console", || Thing(3)).unwrap();
    assert!(!Arc::ptr_eq(&a, &elsewhere));
    assert_eq!(*elsewhere, Thing(3));
}

#[test]
fn kinds_do_not_collide_and_names_are_ordered() {
    let hosts = HostObjects::new();
    let a = hosts.open(A, "x", || Thing(1)).unwrap();
    let b = hosts.open(B, "x", || Thing(2)).unwrap();
    assert!(
        !Arc::ptr_eq(&a, &b),
        "one name under two kinds is two things"
    );

    hosts.open(A, "zulu", || Thing(3)).unwrap();
    hosts.open(A, "alpha", || Thing(4)).unwrap();
    assert_eq!(hosts.names(A), ["alpha", "x", "zulu"]);
    assert_eq!(hosts.names(B), ["x"]);
    assert_eq!(hosts.len(), 4);
    assert!(!hosts.is_empty());
}

#[test]
fn a_type_collision_is_reported_rather_than_papered_over() {
    let hosts = HostObjects::new();
    hosts.open(A, "x", || Thing(1)).unwrap();
    let e = hosts.open(A, "x", || Other).unwrap_err().to_string();
    assert!(e.contains("another type"), "{e}");
}

#[test]
fn closing_a_name_leaves_the_arc_alone() {
    let hosts = HostObjects::new();
    let held = hosts.open(A, "x", || Thing(7)).unwrap();
    assert!(hosts.close(A, "x"));
    assert!(!hosts.close(A, "x"));
    assert!(hosts.get::<Thing>(A, "x").unwrap().is_none());
    assert_eq!(*held, Thing(7), "the holder is unaffected");
    // And a re-open is a fresh object rather than the old one.
    let again = hosts.open(A, "x", || Thing(8)).unwrap();
    assert!(!Arc::ptr_eq(&held, &again));
}

#[test]
fn a_host_may_supply_the_object_itself() {
    let hosts = HostObjects::new();
    let mine = Arc::new(Thing(42));
    hosts.insert(A, "x", Arc::clone(&mine));
    let theirs = hosts.open(A, "x", || Thing(0)).unwrap();
    assert!(Arc::ptr_eq(&mine, &theirs));
}

#[test]
fn a_capture_table_remembers_in_order_and_takes_the_last() {
    let seen: Captured<Thing> = Captured::new();
    assert!(seen.is_empty());
    assert!(seen.take().is_none());

    let first = Arc::new(Thing(1));
    let second = Arc::new(Thing(2));
    seen.push(&first);
    seen.push(&second);
    assert_eq!(seen.len(), 2);
    assert_eq!(seen.all().len(), 2);
    assert_eq!(*seen.last().unwrap(), Thing(2));

    let took = seen.take().unwrap();
    assert!(Arc::ptr_eq(&took, &second));
    assert!(seen.is_empty(), "and the earlier one is forgotten");
}
