# MiChroM Code Collection

A compact set of MiChroM simulation, input-preparation, optimization, quench, resolution, and tutorial examples. The copied notebooks and scripts are ready to adapt; the original project files remain untouched.

## Folders

- `chrom1-4/` — one representative multichain simulation setup, radius-of-gyration/RDP analyses, and genomic-distance scaling.
- `create_inputs/` — selected contact-map preparation, NA filling, and eigenvector-generation files from `optimization/create_inputs`.
- `optimization/` — optimization, production-analysis, Types→IC, contact-map, compartmentalization, knot, and clustering examples.
- `quench/` — one quench analysis notebook and a representative simulation setup.
- `resolution/` — the main resolution and PCA notebooks, a compact benchmark workflow, and compartment-sequence cross-correlation.
- `tutorial/` — two Colab-oriented MiChroM tutorials.

## Notes

This is a selected working collection, not a self-contained software environment. Large datasets and simulation outputs are not bundled. Some files expect local data, OpenMiChroM/OpenMM installations, or cluster settings; adapt those as needed. Machine-specific path prefixes have been replaced with `/path/to/...` placeholders. The full `optimization/create_inputs` tree was about 16 GB, so this folder retains selected code and notebooks rather than its generated data and figures.

## References

1. Oliveira, R. J.; Oliveira Junior, A. B.; Contessoto, V. G.; Onuchic, J. N. “The synergy between compartmentalization and motorization in chromatin architecture.” *The Journal of Chemical Physics* **162**, 114116 (2025). [DOI](https://doi.org/10.1063/5.0239634)
2. Oliveira, R. J.; Mello, M. F.; Cagliari, J.; Mendieta, A.; Brahmachari, S.; Oliveira Junior, A.; Contessoto, V. G.; Onuchic, J. N. “A minimal Hamiltonian predicts genome architecture across resolutions and cell types.” *Journal of Chemical Information and Modeling* (2026). [DOI](https://doi.org/10.1021/acs.jcim.6c02776)
3. Oliveira Junior, A. B.; Mello, M. F.; Oliveira, R. J.; Dodero-Rojas, E.; Brahmachari, S.; Contessoto, V. G.; Onuchic, J. N. “A data-driven chromatin model reveals spatial and dynamic features of genome organization.” *Proceedings of the National Academy of Sciences* **123**(4), e2530583123 (2026). [DOI](https://doi.org/10.1073/pnas.2530583123)

## License

The original code and notebooks in this collection are released under the MIT License; see [LICENSE](LICENSE). The adapted OpenMiChroM full-inversion notebook retains its upstream attribution and license notice in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
