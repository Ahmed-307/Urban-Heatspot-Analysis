# Data Overview

This folder contains the spatial data sources for the urban heat hotspot project in Augsburg.

## `landsat/`

Contains the Landsat 8/9 Level-2 data.

Use this data to derive:

- land surface temperature from `ST_B10`
- optional vegetation indicators such as NDVI from `SR_B4` and `SR_B5`
- optional cloud/shadow filtering using `QA_PIXEL`

This is the main source for the heat target.

---

## `CLMS_UA_LCU_S2021_V025ha_DE033L1_AUGSBURG_03035_V01_R01_20250418.zip`

Contains the Copernicus Urban Atlas Land Use / Land Cover data for Augsburg.

Use this data to derive land-cover features such as:

- built-up share
- green share
- transport share
- water share
- agriculture/open-space share
- dominant land-cover class

This is the main source for describing surface characteristics.

---

## `dom20dom.meta4`

This is the download metadata file for the DSM data.

Important: the actual DSM data is not included directly here. Students should open the `.meta4` file and download the DSM files from the links provided inside it.

Use the DSM to derive urban morphology and openness features such as:

- mean surface height
- maximum surface height
- height variation
- high-object share
- openness proxy
- optional Sky View Factor proxy

This is the main source for describing urban form and enclosure.