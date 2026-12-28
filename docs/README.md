# Documentation index

Start with the [project README](../README.md) for installation and the [project profile](stack.md) for the layout and commands.

## Using BloodTorch

| Read | When you |
| --- | --- |
| [Library guide](library.md) | Call BloodTorch from a Blood program or need the BT01 layout |
| [Tensors](tensor.md) | Allocate, reshape, slice, broadcast, copy or release CPU tensors (unreleased) |
| [Operators](operators.md) | Add, multiply, reduce or matrix-multiply CPU tensors (unreleased) |
| [Autograd](autograd.md) | Record operations and compute gradients (unreleased) |
| [Parameters](parameters.md) | Name, find and share trainable tensors (unreleased) |
| [Layers](layers.md) | Build a model from layers and compute its loss (unreleased) |
| [CUDA tensors](cuda-tensors.md) | Keep tensors on the GPU and run backward there (unreleased) |
| [Composable GPT](composable-gpt.md) | Build the GPT from public layers or compare it with the specialized trainer (unreleased) |
| [Classifier](classifier.md) | Train, save and reload a non-GPT model from its own package (unreleased) |
| [Compatibility matrix](compatibility.md) | Check which operators, dtypes and devices the v0.5 tensor API supports, its numerical limits and what it refuses (unreleased) |
| [Composable GPT example](composable-gpt.md#running-it-from-your-own-project) | Run the GPT and classifier examples from independent projects with `verify/examples.ps1` (unreleased) |
| [Extending](extending.md) | Add your own layer, backward rule and device declaration, or see which operators a convolutional or policy model still needs (unreleased) |
| [Optimizers](optimizers.md) | Update named parameters, schedule the rate and save the state (unreleased) |
| [Worker guide](../runtime/README.md) | Control training through JSON lines |
| [Configuration](configuration.md) | Choose a model shape or look up historical settings |
| [Memory](memory.md) | Estimate or limit memory before training |
| [Snapshots](snapshots.md) | Save, resume or change a model file format |
| [Release 0.4.0](release-0.4.0.md) | Migrate from v0.3.1 or check tested combinations |

## Training features

| Read | When you |
| --- | --- |
| [Accumulation](accumulation.md) | Need an effective batch larger than one chunk |
| [Streaming](stream.md) | Train on documents from disk with a resumable cursor |
| [Attention](attention.md) | Use contexts above 512 |
| [Precision](precision.md) | Use BF16 or FP16 on CUDA |
| [Decoding](decode.md) | Score or generate on CUDA |

## Measurement protocols

| Read | When you |
| --- | --- |
| [Baseline](baseline.md) | Check a change for correctness or speed regressions |
| [Pilot](pilot.md) | Repeat the 10M-class run |
| [Ladder](ladder.md) | Repeat the 32M, 64M and 125M-class runs |
| [Matched comparison](matched.md) | Compare a worker with PyTorch at equal quality |
| [GPU comparison](../GPU.md) | Set up CUDA or repeat the v0.2 comparison |

## Project

| Read | When you |
| --- | --- |
| [Ecosystem](ecosystem.md) | Decide which repository owns a piece of work |
| [Contributing](../CONTRIBUTING.md) | Prepare a change |
| [AI setup record](ai-setup.md) and [plan](ai-setup-plan.md) | Change the agent guides |
