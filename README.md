# Map Stitcher Experiment

## The short version

1. Put the images in one folder.
2. Make sure their filenames sort into the order they were captured.
3. Install Python and the packages listed below.
4. Run `stitch_map.py` with the folder path.
5. Open the `stitched_map.png` file it creates in that folder.

## What you need

- **Python 3** installed and available as `python` in PowerShell.
- The project files: `stitch_map.py`, `requirements.txt`, and this README.
- Two or more image files showing overlapping parts of the same scene.

The program uses **OpenCV** for image processing and **NumPy** for numerical
work. Installing `requirements.txt` installs OpenCV; NumPy is installed as
one of its dependencies.

## Preparing the image folder

### Give the files a useful order

The program sorts filenames alphabetically, without regard to uppercase and
lowercase. That is how it decides which captures are near each other in the
sequence.

For example, zero-padded numbers sort in the intended order:

```text
capture_001.png
capture_002.png
capture_003.png
...
capture_010.png
```

Unpadded numbers may not:

```text
capture_1.png
capture_10.png
capture_2.png
```

Rename or copy the images into a consistently named sequence if alphabetical
order is not capture order. The program does not use timestamps to reorder
them.

### Make sure neighboring captures overlap

Each image needs to share some visible content with at least one nearby
image. Think of laying printed photos on a table: if two photos have no
landmark in common, there is no reliable way for the program to know how far
apart they belong.

More overlap usually gives the program more matching details and a more
reliable join. Very small overlaps, repeated patterns, blank areas, or
large changes between frames can make an alignment ambiguous.

### Supported image files

The script looks for these extensions in the selected folder:

`.bmp`, `.jpeg`, `.jpg`, `.png`, `.tif`, `.tiff`, and `.webp`.

It looks in that folder only; it does not recursively search subfolders.
Files with other extensions are ignored. The selected output file itself is
excluded from the input list, which lets you rerun the program in the same
folder without treating the previous map as another capture.

## The journey from snapshots to map

Here is the whole trip at a glance:

```mermaid
flowchart TD
    A["Image folder"] --> B["Sort names and read images"]
    B --> C["Set input size to fit the memory budget"]
    C --> D["Find visual features in each capture"]
    D --> E["Match nearby captures"]
    E --> F["Reject implausible alignments"]
    F --> G["Connect the strongest reliable overlaps"]
    G --> H["Place each capture on a shared map canvas"]
    H --> I["Correct exposure and blend overlaps"]
    I --> J["Save stitched_map.png"]
```

The sections below explain what those boxes mean in everyday terms and, where
useful, what the program does under the hood.

### 1. It makes a tidy list of the pictures

The script reads supported image files from the chosen folder and sorts them
by filename. It checks that each file can be opened and reads its dimensions.
If fewer than two supported images are found, it stops and explains that it
needs more input.

### 2. It decides how much image data to keep in memory

Large images use more memory. Before loading the captures for stitching, the
program totals their pixel counts and compares that total with the input
budget. If the total is above the budget, it scales every capture down by the
same proportion. It does not enlarge small images.

By default, the budget is **64 megapixels across all input images**. A
megapixel is one million pixels. This budget is about the working size of the
input captures; it is not the final map's size limit.

For example, forty images that total about 37 megapixels fit below the default
budget and are kept at their original dimensions. A larger collection may be
reduced to fit.

There are two separate size controls:

| Control | What it limits | Default |
| --- | --- | ---: |
| `--max-input-megapix` | Total pixels in the images loaded for registration and composition | `64` MP |
| `--max-output-megapix` | Pixels in the finished map | `16` MP |

These are safeguards, not promises that every computer can handle the
maximum. Available memory and image dimensions also matter.

### 3. It looks for recognizable details

To find where pictures overlap, the program first looks for distinctive image
details—such as corners, texture changes, and small shapes. OpenCV's SIFT
feature detector describes these details so they can be compared between
images.

Feature matching is a measuring step, not a reduction of the saved map by
itself. By default, each image is reduced to at most **1 megapixel for this
matching step**. The composition later uses the loaded input images, not these
small feature-search copies.

The matcher compares an image only with captures near it in the sorted list.
The default search window is five positions in either direction. It also
checks across the end of the sequence, so the first and last captures can
match when the captures form a loop.

This local search is intentional: comparing every image with every other
image can produce false matches between repeated-looking areas and can waste
time. If your capture sequence skips around or contains distant overlaps, you
can increase `--neighbor-window`.

### 4. It tests whether a match makes geometric sense

An apparent match is not automatically trusted. For each candidate pair, the
program:

1. Uses a nearest-neighbor feature matcher to find possible correspondences.
2. Keeps a match only when its best candidate is sufficiently better than
   the second-best candidate.
3. Uses RANSAC to estimate a transform while ignoring inconsistent matches.
4. Checks that enough matches agree and that the estimated overlap looks
   plausible.

The default transform is a **homography**. Imagine a flexible sheet of paper
being gently tilted: a homography can account for modest perspective changes
between captures. It is still a flat-image alignment; it cannot correct every
kind of 3D perspective or scene movement.

The optional **affine** transform is more restrictive. It can represent
translation, rotation, scaling, and shear, but not general perspective
changes. Use it when that simpler model matches how the images were taken, or
when you specifically need affine-only alignment:

```powershell
python .\stitch_map.py "C:\Maps\Survey\captures" --transform-model affine
```

This is not the same as rotating a panorama around a camera. The program
aligns image coordinates on a map-like canvas.

Some of the default checks, in plain language:

| Check | Default requirement | Why it exists |
| --- | ---: | --- |
| Promising matches before model fitting | At least 12 | Quickly skips pairs with too few possible correspondences |
| RANSAC inliers | At least 20 | The transform must be supported by enough agreeing details |
| Inlier ratio | At least `0.3` | A reasonable share of the candidate matches must agree |
| Projected image area | Between 50% and 200% of the source area | Rejects extreme expansion or collapse |
| Estimated overlap | At least 8% of the smaller image | Rejects pairs that barely touch |
| Match-point coverage | At least 3% of the source image area | Helps reject matches clustered in one tiny patch |

The confidence setting controls the minimum inlier ratio. Lowering it can
accept weaker overlaps, but can also admit incorrect alignments.

### 5. It builds a dependable route through the captures

The program may find several valid overlaps for one capture. It scores those
connections and builds a **maximum spanning tree**: a set of strong links
that connects the largest group of mutually connected images without making
loops in the placement path.

In everyday terms, each picture is connected to the rest of the map through a
reliable chain of neighboring pictures. This avoids letting a contradictory
loop of noisy measurements pull the map apart.

If an image cannot be connected to the largest reliable group, it is omitted
from the map and the script prints a warning naming the omitted file or
files. If there is no reliable pair to start from, stitching stops with an
error instead of producing a misleading success-shaped output.

### 6. It lays the pictures onto one canvas

The program transforms each included image into the coordinate system of the
map, calculates how much canvas is needed, and warps the image into its place.
The canvas is only scaled down when a size limit requires it; it is never
upscaled to invent extra detail.

OpenCV's perspective remapping has a maximum dimension of 32,767 pixels.
The script therefore keeps each remapped canvas dimension below that
boundary. The output-megapixel cap can reduce it further.

The final map cannot contain more real detail than the original captures.
Increasing the output cap can preserve more captured pixels when the cap was
limiting the result, but it cannot restore details that were not present in
the source images.

### 7. It makes the joins less noticeable

With the default `multiband` blend mode, the program performs three related
tasks:

1. **Exposure compensation:** OpenCV estimates a gain for each warped image
   from its overlaps, helping neighboring captures with slightly different
   brightness agree.
2. **Seam finding:** A graph-cut seam finder chooses where overlapping images
   should meet, favoring a path that is less noticeable in the image content.
3. **Multiband blending:** The images are blended at five spatial scales.
   Broad color transitions are smoothed separately from fine details, which
   usually makes a join less visible than simply placing one image on top of
   another.

The seam masks are expanded slightly before blending to avoid thin uncovered
gaps. This does not move or geometrically correct the images.

**A seam-free result cannot be guaranteed.** If the camera moved in 3D,
nearby objects shifted due to parallax, objects moved between captures, or
the estimated alignments are slightly inconsistent, a seam may remain. A
blender can soften a boundary; it cannot make two different views of the
same object identical.

### 8. It saves the map

By default, the result is written as the PNG file `stitched_map.png` inside
the input folder. OpenCV chooses the file format from the output filename's
extension if you provide a different one; use `.png` when you want the
lossless default format. The terminal prints how many images were included,
how many validated overlaps were found, which transform model was used, and
where the output was saved.

## Command-line reference

Run `python .\stitch_map.py --help` to see these options in the terminal.

| Option | Default | What it does |
| --- | ---: | --- |
| `folder` | Required | Folder containing the captures |
| `-o`, `--output` | `<folder>\stitched_map.png` | Output path; the extension selects the image format |
| `--registration-megapix` | `1.0` | Maximum megapixels per image used to find features. Use `-1` for full resolution. This primarily affects matching work and memory, not the source detail used in the map. |
| `--confidence` | `0.3` | Minimum share of candidate matches that must agree with the estimated transform. Must be between `0` and `1`. |
| `--max-input-megapix` | `64` | Total input megapixel budget. Use `-1` for no cap. |
| `--max-output-megapix` | `16` | Output megapixel cap. Use `-1` for no cap, subject to the remap-dimension limit. |
| `--neighbor-window` | `5` | How many sequence positions away to search for overlaps. Must be at least `1`; wrap-around pairs are also checked. |
| `--transform-model` | `homography` | Choose `homography` or `affine`. |
| `--blend-mode` | `multiband` | Choose `multiband`, `weighted`, `feather`, or `sharpest`. |

### Examples

Use affine-only alignment and write to a different file:

```powershell
python .\stitch_map.py "C:\Maps\Survey\captures" `
  --transform-model affine `
  --output "C:\Maps\Survey\affine-map.png"
```

Allow a larger output when the default cap is limiting the detail:

```powershell
python .\stitch_map.py "C:\Maps\Survey\captures" --max-output-megapix 32
```

Reduce working size if the computer runs out of memory:

```powershell
python .\stitch_map.py "C:\Maps\Survey\captures" `
  --max-input-megapix 32 `
  --max-output-megapix 8
```

Spend more time looking for overlaps across a longer capture sequence:

```powershell
python .\stitch_map.py "C:\Maps\Survey\captures" --neighbor-window 8
```

Use a different overlap blend:

```powershell
python .\stitch_map.py "C:\Maps\Survey\captures" --blend-mode feather
```

### Blend mode guide

| Mode | What it favors | When to try it |
| --- | --- | --- |
| `multiband` | Concealing gentle color and brightness transitions | Best starting point for the least noticeable joins |
| `weighted` | Smoothly averaging overlapping image values, with stronger weight near tile centers | When you want a simple weighted result |
| `feather` | A broad, soft transition based on distance from each image edge | When smooth transitions matter more than keeping every edge crisp |
| `sharpest` | Choosing the image that is furthest from its own boundary at each location | When retaining a crisp source in overlaps matters more than hiding every seam |

The alternative blend modes do not use the multiband mode's exposure
compensation and graph-cut seam selection.

## Troubleshooting

### “Could not find a reliable overlapping image pair”

- Check that the selected folder contains at least two supported image files.
- Check that the filenames sort into capture order.
- Confirm that neighboring captures share visible details.
- If overlaps span farther through the sequence, increase
  `--neighbor-window`.
- If overlaps are weak but still genuine, you can try a lower
  `--confidence`. This makes false matches more likely, so inspect the result.

### One or more images are omitted

The script includes images in the largest group connected by validated
overlaps. Check the warning for filenames, then check whether each omitted
image overlaps a nearby capture and whether repeated patterns might be
confusing the matcher. Try a larger `--neighbor-window` if those images
overlap captures farther away in the sorted sequence.

### The computer runs out of memory

Reduce the input and output budgets, for example:

```powershell
python .\stitch_map.py "C:\Maps\Survey\captures" `
  --max-input-megapix 32 `
  --max-output-megapix 8
```

Reducing `--max-input-megapix` shrinks the images used by the registration
and composition stages. Reducing `--max-output-megapix` shrinks the final
canvas. Both reduce memory use, but reducing the input budget can discard
source detail and reducing the output budget can reduce final resolution.
You can also close other memory-heavy applications and process a smaller
capture set.

`--registration-megapix` controls the feature-search copies. Lowering it can
reduce feature-matching work, but it does not replace the input budget as the
main control on full-resolution composition memory.

### The map is too small or looks soft

- Check whether `--max-output-megapix` is limiting the final canvas. If so,
  try a larger value, such as `32`.
- Check whether `--max-input-megapix` is shrinking the source captures. If
  memory allows, try a larger value or `-1` for no input cap.
- Remember that the output cannot recover detail missing from the original
  captures. Upscaling is not a substitute for higher-resolution input.
- The registration resolution controls how features are found; it is not a
  sharpening setting.

### There is a visible seam, blur, or doubled object

- Check the source captures for changes in viewpoint, moving objects,
  changing shadows, or repeated textures.
- Try `multiband` if another blend mode is selected.
- If a seam crosses a building or another raised object, parallax may mean
  that the object appears in a different position in each capture. Blending
  cannot fully correct that geometric difference.
- More overlap and more distinctive, stationary landmarks generally give
  registration and seam finding better choices.

### A remapping-size error appears

The script limits both the overall canvas and each warped image region to
stay below OpenCV's remapping dimension boundary. If a composition still
fails, try a smaller `--max-output-megapix` and check for a bad alignment
caused by unusual or repetitive image content.

### I do not have a command-line option for a setting

The SIFT feature count, match ratio, RANSAC limits, overlap validation
thresholds, seam-finding scale, and multiband count are implementation
settings in `stitch_map.py`, not command-line options. The CLI exposes the
settings intended to be adjusted for ordinary use. Changing internal
thresholds can affect both reliability and which images are accepted.

## Privacy and file handling

The script reads the selected image files and writes the output image on your
computer. It does not contain code to upload images or send them to a remote
service. It does not alter the original captures.

## Project files

| File | Purpose |
| --- | --- |
| [`stitch_map.py`](./stitch_map.py) | Command-line interface, feature matching, transform estimation, image placement, blending, and output writing |
| [`requirements.txt`](./requirements.txt) | Declares the OpenCV Python package required by the script |
| `README.md` | Installation, usage, pipeline walkthrough, options, limitations, and troubleshooting |

## Technical notes

- Inputs are loaded as OpenCV color images.
- SIFT keypoints are matched using FLANN and a ratio test.
- RANSAC estimates a homography by default or an affine transform when asked.
- Pairwise transform matrices are converted from feature-search scale back to
  the loaded image scale before placement.
- A score-weighted spanning tree supplies the final image-to-map transforms.
- Each image is warped into its own bounded region rather than remapping
  every source image across an unnecessarily large common temporary canvas.
- Multiband seam finding uses a reduced-size view of the warped images; the
  final blending uses the full working images.
- OpenCV's remap boundary is guarded at **32,766 pixels** per dimension.
- The default output cap is **16 megapixels**; setting it to `-1` removes
  that cap, but not the OpenCV dimension guard or the limits of available
  memory.

### Fixed implementation settings

These are documented for readers who want to understand the implementation
or carefully tune it. They are not command-line switches.

| Stage | Setting | Current value |
| --- | --- | ---: |
| Feature detection | Maximum SIFT features per image | `2500` |
| Feature detection | SIFT contrast threshold | `0.01` |
| Candidate matching | FLANN KD-tree count | `4` |
| Candidate matching | FLANN search checks | `40` |
| Candidate matching | Best-match / second-best-match ratio | `0.72` |
| Homography fitting | RANSAC reprojection threshold | `2.0` feature-image pixels |
| Homography fitting | RANSAC maximum iterations | `3000` |
| Homography fitting | RANSAC confidence | `0.995` |
| Affine fitting | RANSAC reprojection threshold | `2.0` feature-image pixels |
| Affine fitting | RANSAC maximum iterations | `2000` |
| Affine fitting | RANSAC confidence / refinement iterations | `0.995` / `10` |
| Pair validation | Promising matches before model fitting | `12` |
| Pair validation | Required agreeing matches after RANSAC | `20` |
| Pair validation | Projected area relative to source | `50%` to `200%` |
| Pair validation | Minimum overlap of smaller image | `8%` |
| Pair validation | Minimum inlier-hull coverage | `3%` |
| Pair validation | Minimum absolute homography scale term | `1e-8` |
| Image warping | Pixel interpolation | Linear |
| Image warping | Validity-mask interpolation | Nearest neighbor |
| Exposure balancing | Compensation model | One gain per image |
| Seam finding | Graph-cut cost | Color difference |
| Seam finding | Maximum dimension of reduced seam-search canvas | `1200` pixels |
| Seam blending | Multiband pyramid levels | `5` |
| Seam blending | Seam-mask expansion kernel | `7 × 7` ellipse |
| Feather and weighted modes | Edge-distance calculation | Euclidean distance (`L2`), mask size `3` |
| Weighted mode | Edge-distance weight | Squared |
| Feather and weighted modes | Finalize accumulator in row blocks | `512` rows |
| Canvas safety | Maximum remap dimension | `32,766` pixels |

The confidence ratio in the pair-validation stage is the user-facing
`--confidence` value, whose default is `0.3`. A candidate pair's tree score
is the number of inliers multiplied by the inlier ratio and the estimated
overlap ratio. The `1e-8` check prevents dividing an unstable homography by
an almost-zero scale term. Weighted blending squares each pixel's distance
from an image edge, so central pixels have stronger influence. The feather
mode uses the unsquared distance.

## Code layout

The project intentionally stays small: the command-line parser, registration
steps, map composition, and blending are kept together in `stitch_map.py`,
with the main workflow divided into named functions. This keeps the
single-command installation and launch experience simple while making each
major stage findable in the source.

## License

No license has been specified in this project. If you plan to redistribute
the code, add a license that reflects how you want others to use it.
