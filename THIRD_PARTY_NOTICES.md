# Third-Party Notices

The code of HeDCA-Bench is under the [MIT License](LICENSE), except for the components below,
which keep the licenses of their authors.

| Component | Where | Origin | License |
|---|---|---|---|
| AVOCADO library | `extras/AVOCADO/`, a git submodule | [dmartinezbaselga/AVOCADO](https://github.com/dmartinezbaselga/AVOCADO), University of Zaragoza (2024), derived from RVO2 (University of North Carolina at Chapel Hill, 2008) | AGPL-3.0-or-later for the modifications of the University of Zaragoza and Apache-2.0 for the RVO2 parts ([LICENSE](https://github.com/dmartinezbaselga/AVOCADO/blob/main/LICENSE)). It is not distributed with this repository: the submodule downloads it, unmodified, from its own repository. |
| HPSTN network, geometry utilities (here compiled by Numba, with the same calculations), and checkpoints | [`src/nn/hpstn/`](src/nn/hpstn/) | [ZCBao/hpstn](https://github.com/ZCBao/hpstn), Copyright (c) 2024 Zhou Chuanbao | MIT: [`src/nn/hpstn/LICENSE`](src/nn/hpstn/LICENSE) |
| RL-RVO network and checkpoints | [`src/nn/rlrvo/`](src/nn/rlrvo/) | [hanruihua/rl_rvo_nav](https://github.com/hanruihua/rl_rvo_nav), Copyright (c) 2022 Ruihua Han | MIT: [`src/nn/rlrvo/LICENSE`](src/nn/rlrvo/LICENSE) |
| RVO2 Library (ported) | [`src/orca.py`](src/orca.py) | [snape/RVO2](https://github.com/snape/RVO2), Copyright 2008 University of North Carolina at Chapel Hill | Apache-2.0: [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt) |
| RVO Library 1.1.1 (ported) | [`src/rvo.py`](src/rvo.py) | [RVO Library](https://gamma.cs.unc.edu/RVO2/downloads/), Copyright 2008 University of North Carolina at Chapel Hill | Apache-2.0: [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt) |
| rl-collision-avoidance (network and weights of Hybrid-RL) | `extras/HybridRL/`, a git submodule | [Acmece/rl-collision-avoidance](https://github.com/Acmece/rl-collision-avoidance) | No license is stated. It is not distributed with this repository: the submodule downloads it from its own repository. |

## Building AVOCADO

The submodule `extras/AVOCADO` is the authors' repository at a fixed commit, without any change.
`extras/pyavocado/` is part of this repository (MIT): it replaces the authors' `setup.py`, which
does not build on Windows nor with CMake 4, and writes everything it generates (the CMake build and
the C++ translated from `avocado.pyx` by Cython) to its own `build/` folder.
