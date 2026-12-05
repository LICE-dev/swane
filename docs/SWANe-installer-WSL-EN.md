# Installing SWANe on Windows via WSL with the installer

On Windows 10 (build 19041 or later) and Windows 11 you can install and run SWANe through **WSL (Windows Subsystem for Linux)** using an **Ubuntu** environment.
Once WSL is installed and updated and the Ubuntu environment is created, the SWANe installer works just like on Linux with a single command and does not require Python beforehand.

## 1. Install and update WSL

Open **PowerShell** (or **Windows Terminal**) **as Administrator** (right-click the icon → *Run as administrator*).

1. If WSL is not installed on your PC yet, install it with:

```powershell
wsl --install --no-distribution
```

> If this is the first time you enable WSL, **restart your computer** when it finishes before continuing.
> If you prefer, `wsl --install` (without `--no-distribution`) also installs the default Ubuntu distribution right away.

2. Update WSL to the latest version (also required for GUI window support via WSLg):

```powershell
wsl --update
```

3. Set WSL 2 as the default version (recommended for performance and compatibility):

```powershell
wsl --set-default-version 2
```

## 2. Create and start the Ubuntu environment

Still from PowerShell (administrator privileges are not required):

1. Install Ubuntu (**Ubuntu 26.04 LTS** recommended):

```powershell
wsl --install -d Ubuntu-26.04
```

> You can list all available distributions with `wsl --list --online`.
> If you ran `wsl --install` without `--no-distribution` in the previous step, Ubuntu is already installed: launch it from the Windows Start menu or by running `wsl`.

2. On first launch, the Ubuntu terminal opens and asks you to choose a Linux **username** and **password** (you will need them later for `sudo` commands).
3. In the newly opened Ubuntu terminal, update the package index and make sure `curl` is installed:

```bash
sudo apt update && sudo apt install -y curl
```

> **Optional — RAM available to WSL2**: by default WSL2 can use at most half of your PC's RAM. For heavier analyses you can raise this limit by creating the file `%USERPROFILE%\.wslconfig` on Windows with contents like the following (adjusting the value to your PC's RAM):
> ```ini
> [wsl2]
> memory=12GB
> ```
> After saving the file, restart WSL from PowerShell with `wsl --shutdown` and reopen Ubuntu.

## 3. Run the installer

From the **Ubuntu** terminal (not PowerShell):

```bash
curl -fsSL https://raw.githubusercontent.com/LICE-dev/swane/main/installer/install_swane.sh | bash
```

> Run it from a terminal where **no** conda environment whose name starts with `swane` (e.g. `swane-env`) is active:
> otherwise it stops before changing anything and asks you to run `conda deactivate`.

## 4. What it asks

Before changing anything the installer asks two questions:

1. **Which conda to use**: it lists every conda it finds (FSL's own excluded) plus *Download and install a new Miniforge*.
   Type `yes` for the first one or the number of another; for a new Miniforge it then asks where to install it.
2. **Where to put the SWANe environments**: it proposes the environments folder of the chosen conda; type `yes` or another folder.

Then:

- **FSL (optional)**: the installer shows the link to the FSL license (free for non-commercial use only) and installs FSL only if you type `yes`.
- **Ubuntu system packages**: it asks once for `sudo` (enter the Linux password chosen in step 2) to install the packages needed by 3D Slicer (including OpenGL/X11), `dc`, `bc`, `tcsh`, `unzip` and the `en_US.UTF-8` locale, which are often missing in WSL Ubuntu images.
  If you answer no, nothing runs with `sudo` and the final summary lists the commands to run yourself.

## 5. What it installs

- **`swane-env`**: a conda environment with Python 3.12, SWANe and all its Python dependencies (dcm2niix included) and Graphviz if not already available.
- **`swane-fsl`** (optional): a minimal FSL in its own conda environment, active only while `swane-env` is active.
- **`swane` launcher** in `~/.local/bin` (the folder is added to your `PATH` in `~/.bashrc` if missing, and it automatically sets the proper graphical platform for WSL).

## 6. Options

Options are passed after `bash -s --`, for example:

```bash
curl -fsSL https://raw.githubusercontent.com/LICE-dev/swane/main/installer/install_swane.sh | bash -s -- --yes --no-fsl
```

| Option | Effect |
| --- | --- |
| `--yes` | Answer yes to every prompt except the FSL license (uses the proposed conda and folder). |
| `--conda-root DIR` | Use the conda installed in `DIR`, without asking. |
| `--accept-fsl-license` | Accept the FSL license without prompting. |
| `--no-fsl` | Do not install or configure FSL. |
| `--miniforge-prefix DIR` | Install Miniforge in `DIR` and use it, without asking. |
| `--install-dir DIR` | Folder for the `swane-env` and `swane-fsl` environments, without asking. |
| `-h`, `--help` | Show the help and exit. |

## 7. Launch

When it finishes, **close and reopen the Ubuntu terminal** (or open a new one from the Start menu or with `wsl -d Ubuntu-26.04`) and run:

```bash
swane
```

You do not need to activate `swane-env`: the launcher does it for you and, thanks to WSLg, the SWANe GUI opens directly on Windows.

> **File access**: from Ubuntu your Windows drives are accessible under `/mnt/c/`, `/mnt/d/`, etc., while from Windows File Explorer you can access Ubuntu files under the **Linux** section. For better performance during processing, keep working and subject folders inside the Ubuntu filesystem (e.g. in your home folder) rather than under `/mnt/c/`.

## 8. What you still have to install by hand

The installer does **not** install the following programs. Download and install their **Linux versions inside the WSL Ubuntu environment** (not as Windows applications), before or after SWANe, following the [Dependencies Guides](https://github.com/LICE-dev/swane/wiki/04-Dependencies-Guides):

| Software | Recommended version | What it is used for |
| --- | --- | --- |
| [FreeSurfer](https://surfer.nmr.mgh.harvard.edu/fswiki/rel7downloads#A8.2.0_release/) | 8.2.0 | Surface-based analyses and segmentations |
| MATLAB Runtime for FreeSurfer (free) | the one FreeSurfer asks for (run `./checkMCR.sh` in `freesurfer/bin`) | Hippocampal/amygdala and brainstem segmentation modules |
| [3D Slicer](https://download.slicer.org/) | 5.12.4 | Viewing the results |

The SWANe Home tab shows which dependencies were detected.
