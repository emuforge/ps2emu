# Savestates

How ps2emu serializes and restores machine state with `forge-state`. Replace the placeholders below
once savestate support is implemented.

## File format and sections

Document the savestate header/magic, compression (if any), and a table of every ordered
`forge-state` section (order, 4-byte tag, current version, owning crate, and contents).

## Save and load protocol

Document what happens on save and load, validation before mutating live state, and how console
battery/memory saves are protected.

## Versioning and compatibility rules

Document how section versions evolve, how `the_saved_layout_of_...` tests pin serialized layouts in
CI, and any limitations.
