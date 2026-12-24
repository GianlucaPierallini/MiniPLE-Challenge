# MiniPLE Challenge — Track A

Fundamentals of Data Science — Sapienza University of Rome.

The project investigates architectural and training modifications to MiniPLE with the aim of improving language modelling performance under a fixed training budget of 3 billion tokens.

The experimental work was divided into two stages.

## Repository structure

| Directory | Contents |
| --- | --- |
| [Baseline 1](Baseline%201/) | Baseline analysis, training and architecture assessment, and individual experiments A1–A5. |
| [Baseline 2](Baseline%202/) | Follow-up experiments, Hard-MTP and Soft-MTP investigations, remote controls and final 3B training and evaluation. |

## Experimental approach

The first stage investigated learning rate scheduling, Muon learning rate, warmup duration, attention window size and multi-token prediction through isolated experiments.

The second stage extended these investigations through additional pilots, combined modifications and full-budget training.

Each directory contains the corresponding documentation, source code modifications and experimental results.

Datasets, model weights and training environments are not included in this repository.
