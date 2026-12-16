# SPARC MS analysis

Statistical companion to *SPARC: Simultaneous 3D T2-FLAIR and T1-weighted
Brain MRI*, prepared for submission to *Radiology*. The prospective study
compared paired SPARC and conventional brain MRI examinations in 11
participants with multiple sclerosis (ClinicalTrials.gov NCT07687693).
Acquisition time was the registered primary outcome. This package covers the
automated lesion and brain-volume agreement outcomes, including the exploratory
lesion-count comparison.

The analysis starts with tabulated measurements. In the study, LST-AI 1.2.0
derived lesion measurements from native-resolution T2-FLAIR and T1-weighted
images, and robust SynthSeg 2.0 in FreeSurfer 8.2.0 provided soft brain volumes
from native T1-weighted images. The alignment measurements come from rigid
native-space T2-FLAIR-to-T1 registration after accounting for the prescribed
image geometry. Image reconstruction, preprocessing, registration,
segmentation, and thresholding are upstream steps.

## Run the manuscript analysis

Use Python 3.12. From this directory, run the following commands on macOS or
Linux.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python analysis.py study_data.csv
```

On Windows, use `py -3.12 -m venv .venv` and replace `.venv/bin/python` with
`.venv\Scripts\python.exe`. To select an output directory, pass
`--output-dir PATH`. The default is `outputs/` in the working directory.
Rerunning in the same directory replaces files with the same names.

## Interactive figures and data

The `gh-pages` branch contains a standalone Bokeh page. The square panels
follow the manuscript layouts. The lesion agreement plots sit above their
Bland–Altman plots. The FLAIR-to-T1 alignment panel (A) and the three
brain-volume comparisons (B–D) are visible together. There are no tabs. Hover over a point to see its measurements and highlight the same
examination across the plots and tables. The highlight stays visible while
you scroll. The tables
display measurements and bounds to one decimal place. The CSV and the
analysis retain source precision. The page embeds Bokeh and the data, so it
needs no Python server or external assets to display.

To rebuild and open the local preview, run:

```sh
.venv/bin/python dashboard.py study_data.csv --output outputs/index.html
```

Open `outputs/index.html` in a browser. The existing `analysis.py`
command produces the manuscript SVGs and numerical summary CSVs.

## Input CSV

`study_data.csv` contains the exact frozen quantitative measurements for
all 11 paired examinations. Each row keeps the conventional and SPARC
measurements and their sensitivity bounds together. Rows are sorted by
ascending SPARC lesion volume at probability threshold 0.50. The CSV
contains only numeric measurements and bounds, with no row identifier,
demographics, examination dates, or source filenames. Alternate
inputs must follow the same schema with complete numeric fields and at least
two paired examinations.

| Column stem | Measurement | Unit |
| --- | --- | --- |
| `lesion_volume_mm3` | LST-AI total lesion volume at probability threshold 0.5 | mm³ |
| `lesion_count` | LST-AI lesion count at probability threshold 0.5 | Integer count |
| `icv_mm3` | SynthSeg intracranial volume | mm³ |
| `white_matter_mm3` | SynthSeg cerebral white matter volume | mm³ |
| `gray_matter_mm3` | SynthSeg cortical gray matter volume | mm³ |
| `alignment_translation_mm` | Residual magnitude of FLAIR-to-T1 translation | mm |
| `alignment_rotation_deg` | Residual FLAIR-to-T1 rotation angle | Degrees |

Each stem has a `_conventional` and a `_sparc` column. Each lesion stem also
has a `_conventional_min`, `_conventional_max`, `_sparc_min`, and `_sparc_max`
column for precomputed threshold-sensitivity bounds in the same unit. The
frozen study inputs used the minimum and maximum of the measurements at
thresholds 0.40 and 0.60, separately for each acquisition and measure. Each
pair of bounds must contain the corresponding measurement at threshold 0.50.
The orange bars show threshold sensitivity. For other data, supply either
all four alignment columns or none. The alignment plot uses the manuscript screen of translation at most
30 mm and rotation at most 15°. The table retains all supplied measurements.

Measurements must be finite and nonnegative. The original logarithmic lesion
scatter plots require strictly positive values and bounds. If these conditions
fail, the script can write the paired summary before it stops at the figure.
A zero conventional denominator yields a missing relative difference and is
excluded from the median and range. The log-ratio calculation uses only pairs
with two strictly positive measurements and requires at least two such pairs.

## Methods and outputs

- **`paired_summary.csv`** reports the number of pairs, median and observed
  range of relative differences, and counts of higher and equal SPARC values.
  Relative differences are `100 × (SPARC − conventional) / conventional`.
  Each brain measure uses its own conventional volume as the denominator.
- **`bland_altman_summary.csv`** reports the number of contributing pairs,
  mean difference, and 95% limits of agreement. Lesion analysis uses
  `log(SPARC / conventional)`. The mean and limits
  (`mean ± 1.96 × sample SD`) are expressed as percentages by applying
  `100 × expm1(value)`. Brain analysis uses absolute paired differences
  (`SPARC − conventional`), with the same sample SD convention and limits
  reported in mL. One mL equals 1,000 mm³.
- **`figure_04_lstai.svg`** reproduces the four-panel lesion figure. The top
  panels show paired values on matched logarithmic axes, with identity lines
  and threshold-sensitivity bars. The bottom panels show back-transformed
  relative differences against the geometric mean of each pair, with the
  geometric mean difference and limits of agreement.
- **`figure_05_brain_volumes.svg`** reproduces Figure 5. Panel A shows
  residual FLAIR-to-T1 alignment. Panels B–D show linear paired-volume
  comparisons with matched axes and identity lines. Panel A is blank for
  alternate inputs without alignment measurements.

The paired summaries follow the study's final manuscript summary. Plotting
follows the source used to assemble Figures 4 and 5, including the original
axis scales and sensitivity bars. The standalone script reads one wide CSV
with precomputed measurements and bounds, and writes the agreement limits as
a separate CSV for use with the manuscript tables.

## Reproducing the study results

The CSV and script reproduce the Automated Agreement results for lesion
volume, lesion count, intracranial volume, cerebral white matter volume, and
cortical gray matter volume. This includes the medians and ranges of paired
relative differences, the counts of higher and equal SPARC values, and the
brain-volume mean differences and limits of agreement reported in the
quantitative rows of Table 2. They reproduce Figure 4A–D, including the
sensitivity bars and the lesion log-ratio Bland–Altman points and limits,
and the alignment and volume comparisons in Figure 5A–D. Rendering can
vary with platform and font versions.

Acquisition times, reader preferences and inter-reader agreement,
demographics, protocol and sequence timing, the sequence schematic (Figure
1), the clinical image panels, display normalization, and anatomical findings
(Figures 2–3) are outside the package. The CSV stores the two endpoints of each sensitivity
range used for Figure 4. It does not contain the full threshold sweep,
source images, segmentation masks, or registration transforms.

## Data release status

The CSV contains exact measurements from a small clinical cohort. Removing
direct identifiers leaves a risk of linkage by distinctive measurement
combinations, including linkage to manuscript case descriptions
or other copies of the measurements. Public distribution of either
`study_data.csv` or the Bokeh page requires confirmation of data-sharing
permissions because both contain the exact measurements. The local Git
ignore rules exclude generated outputs from the source branch.

## Code license

The MIT License covers the analysis code and its documentation.
[Read the license](LICENSE).
