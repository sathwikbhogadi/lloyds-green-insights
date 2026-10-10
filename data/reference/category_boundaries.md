# Transaction category boundary decisions (FR2)

Every transaction gets exactly one of: Fuel, Electricity, Gas, Public Transport,
Home Improvement, Automotive, Utilities, Other.

The category is decided **from the merchant text alone** (not the amount, not
the customer). That keeps labels reproducible and lets the classifier be
evaluated fairly. The generator applies exactly these rules.

| # | Situation | Category | Why |
|---|-----------|----------|-----|
| 1 | Petrol/diesel at a forecourt, incl. supermarket forecourts (`TESCO PFS`, `ASDA PETROL`, `SAINSBURYS PETROL`, `MORRISONS FUEL`) | Fuel | It is liquid road fuel, wherever it is sold |
| 2 | Supermarket shop (`TESCO STORES`, `ASDA SUPERSTORE`) | Other | Groceries, not fuel |
| 3 | Public EV charging (`BP PULSE`, `SHELL RECHARGE`, `POD POINT`, `IONITY`, ...) | Electricity | It is electricity; keeps "Fuel" = liquid fuel so EV and petrol signals don't mix |
| 4 | `BP`, `SHELL` without PULSE/RECHARGE | Fuel | Forecourt brands |
| 5 | Servicing, tyres, MOT, parts, parking, car wash, tolls, car insurance, vehicle tax, breakdown cover, car-finance repayments | Automotive | Cost of owning a vehicle, not energy for it |
| 6 | `DART CHARGE` (Dartford toll) | Automotive | A toll, not EV charging, despite the word "CHARGE" |
| 7 | Energy supplier payment where text names the fuel: `<SUPPLIER> ELEC` / `ELECTRICITY` | Electricity | Fuel is identifiable |
| 8 | Energy supplier payment where text names the fuel: `<SUPPLIER> GAS SUPPLY` | Gas | Fuel is identifiable |
| 9 | Energy supplier payment with no fuel named (`OCTOPUS ENERGY`, `BRITISH GAS`, `<SUPPLIER> DUAL FUEL`) | Utilities | Can't split electricity vs gas from the text; the carbon engine uses the energy-usage table, not these payments |
| 10 | `BRITISH GAS SERVICES`, `HOMESERVE` (boiler/home cover) | Home Improvement | Home maintenance, not energy supply |
| 11 | Water, broadband, phone, TV | Utilities | Household services |
| 12 | Council tax, rent, mortgage payments | Other | Housing costs, not utilities |
| 13 | Rail, bus, coach, TfL, shared bikes/e-scooters (`LIME*RIDE`, `SANTANDER CYCLES`) | Public Transport | Shared transport |
| 14 | Taxis and ride-hailing (`UBER *TRIP`, `BOLT.EU`, `ADDISON LEE`) | Other | Private car trips, not public transport |
| 15 | DIY stores, builders' merchants, local trades (`<TOWN> ROOFING LTD`, `<TOWN> INSULATION LTD`) | Home Improvement | Spending on the home |
| 16 | Refunds (`REFUND <MERCHANT>`, credit) | Same as the merchant | Category follows the merchant, the direction is in `debit_credit` |
| 17 | Salary and transfers | Other | Income, not spending |
