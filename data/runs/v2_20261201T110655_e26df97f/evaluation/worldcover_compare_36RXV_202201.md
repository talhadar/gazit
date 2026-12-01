# Class map vs WorldCover 2021

Baseline: `data/predictions/v2_20261110T071335_14aeb84c/single/36RXV_202201_class.tif`
Candidate: `data/predictions/v2_20261201T110655_e26df97f/seasonal/36RXV_202201_class.tif`

## Headline: WorldCover class → predicted agricultural

| WorldCover class | baseline | candidate | change |
|---|---:|---:|---:|
| shrub | 43.3% | 21.8% | -21.5 pp |
| grass | 30.8% | 9.4% | -21.3 pp |
| bare | 31.5% | 12.9% | -18.6 pp |
| built | 11.6% | 5.0% | -6.6 pp |
| *whole map agricultural* | 39.9% | 30.7% | -9.2 pp |

## Baseline: share of each WorldCover class predicted as each class

| WorldCover class | pixels | water | agricultural | human_made | other |
|---|---:|---:|---:|---:|---:|
| 10 tree | 1,327,768 | 0.1% | 69.9% | 19.9% | 10.1% |
| 20 shrub | 850,173 | 0.3% | 43.3% | 18.9% | 37.6% |
| 30 grass | 1,058,859 | 0.1% | 30.8% | 8.9% | 60.1% |
| 40 cropland | 5,362,651 | 0.1% | 82.8% | 3.6% | 13.5% |
| 50 built | 1,739,501 | 0.2% | 11.6% | 84.9% | 3.4% |
| 60 bare | 747,177 | 1.2% | 31.5% | 32.1% | 35.3% |
| 80 water | 5,223,829 | 99.9% | 0.0% | 0.1% | 0.0% |
| 90 wetland | 2,049 | 7.6% | 85.3% | 2.9% | 4.2% |
| cropland + tree (agricultural reference) | 6,690,419 | 0.1% | 80.2% | 6.9% | 12.8% |

## Candidate: share of each WorldCover class predicted as each class

| WorldCover class | pixels | water | agricultural | human_made | other |
|---|---:|---:|---:|---:|---:|
| 10 tree | 1,327,768 | 0.1% | 49.8% | 29.7% | 20.4% |
| 20 shrub | 850,173 | 0.0% | 21.8% | 14.4% | 63.8% |
| 30 grass | 1,058,859 | 0.0% | 9.4% | 4.2% | 86.4% |
| 40 cropland | 5,362,651 | 0.0% | 72.1% | 2.3% | 25.6% |
| 50 built | 1,739,501 | 0.0% | 5.0% | 84.6% | 10.3% |
| 60 bare | 747,177 | 0.2% | 12.9% | 16.1% | 70.7% |
| 80 water | 5,223,829 | 99.9% | 0.0% | 0.1% | 0.1% |
| 90 wetland | 2,049 | 6.6% | 88.6% | 1.6% | 3.2% |
| cropland + tree (agricultural reference) | 6,690,419 | 0.0% | 67.7% | 7.7% | 24.5% |
