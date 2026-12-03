import Lean

namespace Packing

/-- Occurrence IDs index the source lengths of one optimizer window. -/
structure Certificate where
  capacity : Nat
  padded : Bool
  lengths : Array Nat
  bags : List (List Nat)
  deriving Lean.FromJson

def ids (c : Certificate) : List Nat := c.bags.flatten

def used (c : Certificate) (bag : List Nat) : Nat :=
  let ns := bag.map (fun i => c.lengths[i]?.getD 0)
  if c.padded then bag.length * ns.foldl max 0 else ns.sum

def accepted (c : Certificate) : Bool :=
  (ids c).all (fun i => decide (i < c.lengths.size)) &&
  ((List.range c.lengths.size).all (fun i => (ids c).count i == 1) &&
    c.bags.all (fun bag => decide (bag ≠ [] ∧ used c bag ≤ c.capacity)))

theorem accepted_in_range (c : Certificate) (ok : accepted c = true)
    (i : Nat) (mem : i ∈ ids c) : i < c.lengths.size := by
  simp only [accepted, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq,
    beq_iff_eq] at ok
  exact ok.1 i mem

theorem accepted_exactly_once (c : Certificate) (ok : accepted c = true)
    (i : Nat) (hi : i < c.lengths.size) : (ids c).count i = 1 := by
  simp only [accepted, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq,
    beq_iff_eq] at ok
  exact ok.2.1 i (List.mem_range.mpr hi)

theorem accepted_capacity (c : Certificate) (ok : accepted c = true)
    (bag : List Nat) (mem : bag ∈ c.bags) : bag ≠ [] ∧ used c bag ≤ c.capacity := by
  simp only [accepted, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq,
    beq_iff_eq] at ok
  exact ok.2.2 bag mem

/-- Bounds visited by the OpenCL forward kernel for a query in [start, stop). -/
def visited (start query key : Nat) : Prop := start ≤ key ∧ key ≤ query

theorem visits_exact_local_prefix {start query key : Nat} (hq : start ≤ query) :
    visited start query key ↔ ∃ p, key = start + p ∧ p ≤ query - start := by
  constructor
  · intro ⟨h₁, h₂⟩
    exact ⟨key - start, by omega, by omega⟩
  · rintro ⟨p, eq, hp⟩
    unfold visited
    omega

theorem cross_document_invisible {start stop query key : Nat} (hq : query < stop)
    (outside : key < start ∨ stop ≤ key) : ¬ visited start query key := by
  unfold visited
  omega

theorem future_invisible {start query key : Nat} (later : query < key) :
    ¬ visited start query key := by
  unfold visited
  omega

theorem next_target_count (tokens : List Nat) :
    (tokens.zip tokens.tail).length = tokens.length - 1 := by
  cases tokens <;> simp

end Packing
