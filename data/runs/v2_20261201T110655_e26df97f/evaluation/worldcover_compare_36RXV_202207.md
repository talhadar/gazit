# Class map vs WorldCover 2021

Baseline: `data/predictions/v2_20261110T071335_14aeb84c/single/36RXV_202207_class.tif`
Candidate: `data/predictions/v2_20261201T110655_e26df97f/seasonal/36RXV_202207_class.tif`

## Headline: WorldCover class → predicted agricultural

| WorldCover class | baseline | candidate | change |
|---|---:|---:|---:|
| shrub | 34.0% | 23.6% | -10.4 pp |
| grass | 25.8% | 12.9% | -12.9 pp |
| bare | 23.2% | 21.6% | -1.6 pp |
| built | 6.8% | 5.6% | -1.2 pp |
| *whole map agricultural* | 30.1% | 32.5% | +2.4 pp |

## Baseline: share of each WorldCover class predicted as each class

| WorldCover class | pixels | water | agricultural | human_made | other |
|---|---:|---:|---:|---:|---:|
| 10 tree | 1,327,768 | 0.2% | 63.5% | 23.6% | 12.7% |
| 20 shrub | 850,173 | 0.4% | 34.0% | 12.7% | 52.8% |
| 30 grass | 1,058,859 | 0.1% | 25.8% | 4.0% | 70.1% |
| 40 cropland | 5,362,651 | 0.0% | 59.7% | 3.0% | 37.2% |
| 50 built | 1,739,501 | 0.2% | 6.8% | 83.7% | 9.2% |
| 60 bare | 747,177 | 0.9% | 23.2% | 22.2% | 53.7% |
| 80 water | 5,223,829 | 99.9% | 0.0% | 0.0% | 0.1% |
| 90 wetland | 2,049 | 6.3% | 77.9% | 2.0% | 13.8% |
| cropland + tree (agricultural reference) | 6,690,419 | 0.1% | 60.5% | 7.1% | 32.3% |

## Candidate: share of each WorldCover class predicted as each class

| WorldCover class | pixels | water | agricultural | human_made | other |
|---|---:|---:|---:|---:|---:|
| 10 tree | 1,327,768 | 0.1% | 55.9% | 23.0% | 21.1% |
| 20 shrub | 850,173 | 0.1% | 23.6% | 8.0% | 68.3% |
| 30 grass | 1,058,859 | 0.0% | 12.9% | 2.0% | 85.1% |
| 40 cropland | 5,362,651 | 0.0% | 73.8% | 1.5% | 24.8% |
| 50 built | 1,739,501 | 0.1% | 5.6% | 79.5% | 14.8% |
| 60 bare | 747,177 | 0.5% | 21.6% | 10.8% | 67.1% |
| 80 water | 5,223,829 | 99.9% | 0.0% | 0.0% | 0.1% |
| 90 wetland | 2,049 | 6.8% | 69.4% | 0.5% | 23.3% |
| cropland + tree (agricultural reference) | 6,690,419 | 0.0% | 70.2% | 5.7% | 24.0% |
