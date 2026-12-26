# Changelog

## 0.2.0

- One NaN result silenced the drift alert for good (and could panic); a drift
  that is not a number now raises it.
- An infinite difference is violated even with an infinite epsilon.
- The budget no longer keeps every difference in memory.
- README describes what is checked: two numbers you supply.
