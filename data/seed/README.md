# Seed Dataset & Victorian Open Data Provenance

This directory contains an **illustrative Greater Melbourne baseline dataset** (40 representative suburbs, stored with `source="seed_dffh"` and `source="seed_csa"`) aligned to Victorian Government open data schemas so local development, unit tests, and CI can run reproducibly without manual downloads.

Official workbook imports (`source="dffh_xlsx"` and `source="csa_xlsx"`) take precedence over seed rows: re-running the baseline seed will never overwrite existing official rows.

## Official Data Sources & Attribution

- **Median Weekly Rents**: Adapted from the Victorian Department of Families, Fairness and Housing (DFFH) / Homes Victoria *Quarterly Rental Report — Moving Annual Rents by Suburb*, available via [DataVic](https://www.data.vic.gov.au/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Recorded Crime Statistics**: Adapted from the [Crime Statistics Agency (CSA) Victoria](https://www.crimestatistics.vic.gov.au/download-data) *Recorded Offences* tables, used under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Suburb Geography & Population**: Adapted from the [Australian Bureau of Statistics (ABS) 2021 Census](https://www.abs.gov.au/census/find-census-data/datapacks) Suburbs and Localities (SAL), used under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Ingesting Official Quarterly Releases

To ingest fresh official `.xlsx` workbooks downloaded from DataVic and CSA Victoria on top of the baseline suburb catalog:

```bash
uv run poe ingest --dffh-xlsx path/to/Moving_Annual_Rents_by_Suburb.xlsx --period 2026-Q2 --csa-xlsx path/to/CSA_Recorded_Offences.xlsx --crime-year 2026
```
