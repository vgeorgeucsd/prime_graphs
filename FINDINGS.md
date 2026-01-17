Interpretation of what you’re seeing (anything interesting?)

Yes — there’s one genuinely interesting thing, and one “this is expected / not very diagnostic yet.”

1) The “kinase / phosphorylation / cell cycle” mega-module dominates (expected)

For baseline, prime_nonprime, directedlap, and Infomap cluster 1, the top terms are all the same broad signaling program (phosphorylation/kinase/cell cycle). That’s basically the “big hubby signaling blob” you get when you:

restrict targets to PD-associated genes, and

use TRRUST (which is TF/regulation heavy and tends to pull signaling genes).

So this doesn’t distinguish methods much on the targets-only view.

Also note: your selection by ot_mean still picks only one cluster for most methods because almost all other target clusters have <10 scored targets, so they’re excluded. That’s why Infomap is the only one that gives a second cluster (n=21).

2) Infomap cluster 2 is the standout (interesting)

Infomap’s second cluster (n=21) is enriched for Monoamine GPCRs / amine ligand-binding receptors / GPCR amine receptor activity — that’s very plausible PD biology (dopaminergic/monoaminergic signaling). That’s a real “state-of-the-art baseline finds something coherent” result.

Right now, none of the other methods surfaced an equivalently clean receptor module under your current selection constraints.
