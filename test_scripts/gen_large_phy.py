#!/usr/bin/env python3
"""Generate a large synthetic DNA alignment (PHYLIP) for a paired CPU-vs-GPU
full-pipeline iqtree3 run.  One alignment file is produced and reused verbatim
for BOTH the CPU and GPU runs so the comparison is apples-to-apples on identical
data.

Usage: gen_large_phy.py <ntaxa> <nsites> <outfile> [seed]
"""
import sys, random

def main():
    ntaxa   = int(sys.argv[1])
    nsites  = int(sys.argv[2])
    outfile = sys.argv[3]
    seed    = int(sys.argv[4]) if len(sys.argv) > 4 else 42

    rng = random.Random(seed)
    bases = "ACGT"

    # Taxon names must be <= 10 chars for strict PHYLIP; IQ-TREE 3 is tolerant,
    # but keep them short to be safe across PHYLIP parsers.
    taxa = ["taxon%03d" % i for i in range(ntaxa)]
    # Pad names to fixed width (10 chars) for clean PHYLIP header parsing.
    width = 10
    for t in taxa:
        assert len(t) <= width, t

    lines = ["%d %d" % (ntaxa, nsites)]
    for i in range(ntaxa):
        seq = "".join(rng.choice(bases) for _ in range(nsites))
        # strict PHYLIP: name + whitespace + sequence (name left-justified 10 wide)
        lines.append(taxa[i].ljust(width) + " " + seq)

    with open(outfile, "w") as f:
        f.write("\n".join(lines) + "\n")

    import os
    print("wrote %s : %d taxa x %d sites (%d bytes)"
          % (outfile, ntaxa, nsites, os.path.getsize(outfile)))

if __name__ == "__main__":
    main()
