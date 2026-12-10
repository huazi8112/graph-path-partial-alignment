# Offline verification example

`offline_replay/` contains the existing projected S10 saved-result example.
Run `python reproduce.py demo` from the repository root. It checks the sealed
inputs, recomputes two analyses and compares the resulting numerical tables.
The exact inputs are described in its retained README and projection binding.
Original counts, gene names, spatial coordinates and native graph-row identifiers
were removed before this example was created. A new or edited binary example
requires content review and an updated identity binding.
