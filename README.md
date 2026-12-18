# Scientific Web Viewer

A lightweight browser-based viewer for images and TIFF stacks on remote machines. Designed for scientific imaging workflows where you SSH into a server and want to quickly inspect data without transferring files.

## Features

- View single images (PNG, JPEG, BMP, GIF, WebP) and TIFF stacks
- Frame-by-frame scrubbing for z-stacks and time series (slider, arrow keys, play/pause)
- Adjustable contrast (min/max sliders, auto-contrast at 2nd/98th percentile)
- Handles uint8, uint16, int16, and float32 data
- PDF reader (PDF.js): continuous scroll, selectable and searchable text, zoom and fit-to-width, dark mode, and it remembers your page per file
- Python helpers for displaying numpy arrays and matplotlib figures
- Runs on localhost behind an SSH tunnel — no data leaves the machine

## Setup

### Requirements

Python 3.10+ with: `flask`, `numpy`, `pillow`, `tifffile`

### Install

```bash
git clone git@github.com:bantin/scientific-web-viewer.git
```

### Start the server

```bash
# Manual
./start.sh

# Or with systemd (auto-start on boot)
cp web-viewer.service ~/.config/systemd/user/
# Edit the service file to point to your install path and Python env
systemctl --user daemon-reload
systemctl --user enable --now web-viewer.service
```

### SSH tunnel

Add to your local `~/.ssh/config`:

```
Host myserver
    HostName <your-server>
    User <your-user>
    LocalForward 8089 localhost:8089
```

## Usage

### From the shell

Source `view.sh` in your `.bashrc`:

```bash
source /path/to/scientific_web_viewer/view.sh
```

Then:

```bash
view /path/to/image.tiff        # prints a clickable URL
view paper.pdf                   # opens the PDF reader
view .                           # lists all images in current directory
```

### From Python

```python
import sys
sys.path.insert(0, "/path/to/scientific_web_viewer")
from show import show, show_array, show_figure

# Existing file
show("/path/to/stack.tiff")

# Numpy array
show_array(my_array, name="voltage_trace")

# Matplotlib figure
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots()
ax.plot(data)
show_figure(fig, name="summary")
```

Each call prints a clickable `http://localhost:8089/view?path=...` URL.

### Directly in the browser

Navigate to `http://localhost:8089/view?path=/absolute/path/to/file.tiff`

## PDF reader

PDFs open in a reader built on [PDF.js](https://mozilla.github.io/pdf.js/), vendored in `static/pdfjs/` (version in `static/pdfjs/VERSION`). Pages render lazily as you scroll, and the text layer lets you select, copy, and search with Ctrl+F.

Keys: `+`/`-` zoom, `w` fit width, `f` fit page, `d` dark mode, `g` go to page. Arrow keys, PgUp/PgDn, and Space scroll.

The last page, zoom, and dark-mode setting are saved per file in the browser's localStorage. Add `#page=N` to the URL to open at a specific page.

## Claude Code integration

To let Claude Code use the viewer, install `show-image.md` as a skill. Claude Code loads skills from folders containing a `SKILL.md`, so link the file into one:

```bash
mkdir -p ~/.claude/skills/show-image
ln -s /path/to/scientific_web_viewer/show-image.md ~/.claude/skills/show-image/SKILL.md
```

Use `/path/to/project/.claude/skills/` instead of `~/.claude/skills/` to install it for one project only.
