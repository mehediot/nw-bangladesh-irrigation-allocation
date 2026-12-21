# Deflation method

The deflator is the Bangladesh Bureau of Statistics (BBS) national general Consumer Price Index (CPI), rebased to FY2021-22 = 100. The target FY2025-26 annual average is **143.05**. Historical FY2005-06-base values were rebased as:

`CPI_new_base = CPI_old_base / 306.18 × 100`

and every nominal value was converted as:

`FY2025-26 value = nominal value × 143.05 / source-period CPI`

For three-year BBS price averages, each annual price was deflated using its own annual CPI before taking the arithmetic mean. Government procurement prices were adjusted using the mean monthly CPI over the relevant procurement window: 24 April–31 August 2025 for Boro and 24 April–31 July 2025 for wheat.

### CPI values used

| Period | General CPI, FY2021-22=100 |
|---|---:|
| FY2013-14 | 63.714 |
| FY2015-16 | 71.807 |
| FY2016-17 | 75.714 |
| FY2017-18 | 80.090 |
| FY2019-20 | 89.248 |
| FY2020-21 | 94.206 |
| FY2021-22 | 100.000 |
| FY2022-23 | 109.020 |
| FY2023-24 | 119.630 |
| FY2024-25 | 131.620 |
| FY2025-26 | 143.050 |

Sources: [BBS CPI historical and rebased series](https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-bbs/2026/2/d6ca29af-902c-4ca5-91ab-40653dfc888d.pdf) and [BBS CPI Table 1.3, November 2026](https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-bbs/2026/11/d9032fc8-b3a7-4b53-b253-e87fe3c016cc.pdf). The annual FY2025-26 CPI is also reported by Bangladesh Bank in its [October 2026 Major Economic Indicators](https://www.bb.org.bd/pub/monthly/selectedecooind/2026_october.pdf).

## Input conventions

- Wheat production cost is assigned to **FY2024-25**.
- Lentil production cost is treated as a May–June 2020 survey value (FY2019-20).
- Maize production cost and the high maize price are treated as 2025-harvest (FY2024-25) values.
- The Boro production-cost estimate for the 2026 season is assigned to FY2025-26 and is not inflated again.
- The June 2025 monthly CPI is 133.858 in the procurement-window calculation.
- Historical BMDA hourly rates and Boro irrigation-cost comparators were also deflated. The 2013 press-reported rates use FY2013-14; the BMDA schedule effective 1 February 2018 uses FY2017-18; the December 2020 rates use FY2020-21.
