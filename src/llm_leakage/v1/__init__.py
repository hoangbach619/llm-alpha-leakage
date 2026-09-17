"""The v1 design, kept runnable and quarantined from the v2 statistics.

v1 scored the recall probe by pooling every (ticker, month) pair in a window into
one confusion matrix and reading off directional accuracy. v2 scores the same
cached responses cross-sectionally. The two answer different questions and the
v1 result is superseded, but it is not deleted, for three reasons.

The forecast-framed information-coefficient test in ``core_test`` is the control
for the framing contrast the paper reports: asked to forecast rather than to
recall, the same model on the same months shows essentially no cross-sectional
skill. Removing it would remove the comparison.

The pooled directional-accuracy statistic in ``leakage`` is what the v2 pipeline
reproduces to show that the two designs are computed on identical data, which is
what licenses describing v1 as diluted rather than as wrong.

And the v1 artefacts in ``results/`` are cited in the paper. Code that generated
a published number stays in the tree.

Nothing here is imported by the v2 statistics. The one shared piece, Welch's
t-test, was lifted into ``llm_leakage.stats.welch`` so the dependency runs in
neither direction. The full v1 design is preserved at git tag `v1-pooled-sign`.
"""
