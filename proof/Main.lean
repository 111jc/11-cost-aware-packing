import Lean
import Packing

open Packing

def main (args : List String) : IO Unit := do
  let [path] := args | throw (IO.userError "Expected one JSON-lines certificate file")
  let payload ← IO.FS.readFile path
  let mut count := 0
  for line in payload.splitOn "\n" do
    if !line.trim.isEmpty then
      let parsed ← IO.ofExcept (Lean.Json.parse line >>= (Lean.fromJson? (α := Certificate)))
      unless accepted parsed do
        throw (IO.userError s!"Rejected schedule on line {count+1}")
      count := count + 1
  unless count > 0 do throw (IO.userError "Empty certificate stream")
  IO.println s!"Accepted {count} optimizer-window schedules"
