# Third-party notices and data scope

The software licence in `LICENSE` covers the code written for this project. It does not cover the third-party data below, which keep their own terms.

## RECON-SL data and derivatives (CC BY 4.0)

Algama, C. R., Fernando, I., Chandana, M., Ranage, P., Dissanayake, D., Ramos, J., & Amarasinghe, K. (2025). *Residential electricity consumption: Dataset combining multi-round longitudinal surveys and energy provider data*. https://doi.org/10.21227/n1dk-q860. Source copy: Zenodo record 15023048, https://zenodo.org/records/15023048. Licence: Creative Commons Attribution 4.0 International, https://creativecommons.org/licenses/by/4.0/.

The household loads in `hybrid_YYYY_15min.npz` are derived from RECON-SL. Changes made: 70 pseudonymous household IDs and 14 complete days (31 October to 13 November 2023) were selected, import power was derived from register increments, the source days were mapped to a new calendar for 2021-2025, and the demand was scaled and raked to the S110 daily and quarter-hour targets. The result is a synthetic scenario, not a measured year of homes in Kuching. No endorsement by the creators is implied.

## NASA POWER data

National Aeronautics and Space Administration. (2026). *POWER hourly point data: Kuching, 2021–2025* [Data set]. https://power.larc.nasa.gov/

The weather fields and the calculated PV output in `hybrid_YYYY_15min.npz` come from NASA POWER hourly point data for Kuching (MERRA-2 meteorology and CERES SYN1deg solar fluxes), held over four 15-minute intervals. These are grid estimates, not rooftop measurements.

## S110 load shape

Ibrahim, S. H., Baharun, A., Mohd Nawi, M. N., & Chai, C. J. (2015). Efficient planning of electrical distribution system for consumers in Sarawak, Malaysia. *Jurnal Teknologi, 72*(1), 103–109. https://repo.uum.edu.my/id/eprint/18725/

The terrace-class representative day of that paper (Figure 4) was digitised and used only to calibrate the scale and shape of the loads. The paper is not included.

## NLR (formerly NREL) Oahu Solar Measurement Grid

Sengupta, M., & Andreas, A. (2010). *Oahu solar measurement grid (1-year archive): 1-second solar irradiance; Oahu, Hawaii (Data)* (NREL/DA-5500-56506). National Renewable Energy Laboratory. https://doi.org/10.5439/1052451

Used only by `subminute_lite.py` for cloud transients at 1 s. The data are not included in this repository. Download them from the source.

## Software

Python packages, OpenDSS and PyTorch keep their own licences. `requirements.txt` lists the tested versions.
