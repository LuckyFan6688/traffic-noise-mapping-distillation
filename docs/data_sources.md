# Data sources and access

The study concerns morning-peak road noise within the outer ring of Tianjin, the first ring of Shijiazhuang and the second ring of Beijing. The public code starts with registered rasters. It also provides a helper for rasterizing corrected vectors. Acquisition, manual editing, traffic assignment, field campaigns and acoustic simulation precede that boundary.

## Imagery and spatial predictors

| Input | Documented origin and preparation | Resolution, dates and access |
| --- | --- | --- |
| RGB | Three-band, byte-valued satellite imagery. Private georeferenced tiles were aligned in WGS 84 / UTM zone 50N. | Representative projected pixel sizes are about 0.925 m in Tianjin, 1.346 m in Shijiazhuang and 1.194 m in Beijing. These describe the stored grids. The original sensor, platform, acquisition dates, retrieval method, native ground sampling distance and redistribution terms remain unverified. Use separately authorized imagery. |
| Roads | © OpenStreetMap contributors. Road centerlines were filtered for relevance and registered against imagery. Obtain a permitted extract for the study area and retain the required attribution. Widths in metres were used to buffer the centerlines. | The exact snapshot, filtering list and provenance of every assigned road width are unresolved. Consult the data provider's terms. No extract accompanies the code. |
| Road mask, width and distance | Rasterized road footprint (0 or 1), assigned width in metres, and projected Euclidean distance in metres to the nearest road-mask cell. Compute distance before clipping windows. | Inspected grids are about 0.925 m in Tianjin and 2 m in the other cities. Source-specific rasterization and edits should be preserved for exact comparison. |
| Buildings | AMap building data for all three cities. Satellite interpretation was used to remove demolished buildings and add new ones. Street-view checks and site surveys informed corrected story counts. Height is three metres per corrected story. | The height grids inspected have the same nominal spacing as the road layers. Exact vintage and access route are undocumented. Obtain the required provider permissions separately. |

The optional `rasterize_priors` helper takes already corrected metric heights and widths. Pass the rasterization convention explicitly. The archived preparation material contains multiple grid and boundary treatments. It is insufficient to reconstruct every vector edit from a fresh extract.

## Traffic and fieldwork

| Source | Acquisition and use | Coverage and limitations |
| --- | --- | --- |
| Tianjin travel demand | Weekday trips from the Fifth Tianjin Comprehensive Travel Survey informed time- and mode-specific origin-destination matrices. A user-equilibrium assignment generated link flows. | Morning-peak simulation inputs. The precise survey dates, link files, complete assignment settings and access agreement are unavailable here. |
| Beijing and Shijiazhuang traffic | AMap link volume and speed observations for 16 days in 2025, sampled every five minutes and aggregated to 15-minute windows with equivalent hourly flow. Mean flows by vehicle type, speed and truck share supported simulation. | Exact dates, extraction endpoint and entitlement are unconfirmed. Obtain access from the provider under applicable terms. |
| Field sound measurements | The research team used Class 2 AWA5688 meters and HS6020 calibrators at 21 Tianjin sites, with 10 minutes per site in the morning peak. Measurement avoided precipitation and thunderstorms, winds at or above 5 m/s and nearby reflecting surfaces within 3.5 m. Interference prompted a restart. | These point observations checked simulations in Tianjin. They supplied no training labels or calibration targets. Exact dates and release arrangements remain unconfirmed. No monitoring locations or observations are included. |

## Simulation-derived labels

The research team produced scenario maps in commercial CadnaA using CNOSSOS-EU. The documented settings are a 4 m receiver height, 10 m calculation grid, average building absorption coefficient 0.4 and ground factor 0.2. Inputs include roads, buildings, link flows, speeds and vehicle composition for the morning peak. These traffic variables enter the acoustic simulation only. Model inputs contain imagery and the specified spatial predictors.

The CadnaA version, project files, exact clock interval, complete remaining settings and a reproducible acquisition route for the generated maps were not established. Recreating this upstream stage requires appropriate software access and project-specific manual work. Model scores measure agreement with simulated levels in dB(A). The 256-pixel grid interpolates the acoustic field and does not increase the native simulation resolution.

No data access is promised. Third-party materials remain subject to their providers' terms. The authors have yet to specify access conditions for the simulation maps and field records.
