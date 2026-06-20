# TTC

This repository contains the expert annotations and research code used in
**TTC: Term-Tree Coupled Agents for Pedagogical Vocabulary Construction**.
We constructed an evaluation dataset for pedagogical vocabulary construction in electricity domain. The dataset is released in `data/annotations/`. 


The code is organized as follows:
- `src/ttc/`: candidate generation, term-tree construction, agents, and decoding.
- `scripts/`: data preparation and the end-to-end TTC runner.
- `prompts/baselines/`: prompts used by the direct, optimized, and in-context baselines.
- `prompts/ttc/`: prompts used by TTC candidate generation and agents.
- `configs/`: fixed decoder weights and expert-written rule features. Note that we leave domain term lists empty which is subject to experimental adjust based on expert advice.
- `data/annotations/`: annotations from the two experts.
