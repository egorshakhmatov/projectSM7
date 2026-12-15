"""Common forecast contract from the 30-day technical specification."""
STEP_MINUTES = 15
HORIZON_DAYS = 30
HORIZON_MINUTES = HORIZON_DAYS * 24 * 60
HORIZON = HORIZON_MINUTES // STEP_MINUTES
WINDOW = 52
SEASONAL_PERIOD_DAYS = 35
SEASONAL_PERIOD = SEASONAL_PERIOD_DAYS * 24 * 60 // STEP_MINUTES
SEASONAL_LOOKBACK = SEASONAL_PERIOD - HORIZON
MODEL_WINDOWS = dict(gru=WINDOW, arima=WINDOW, ttm_r2_linear=1536, ttm_r2_full=1536,
                     ttm_r3_linear=3072, ttm_r3_full=3072)
# Same forecast origins and targets for every model, with the longest real context.
MIN_HISTORY = max(*MODEL_WINDOWS.values(), SEASONAL_LOOKBACK + 1)
BASELINE_SPEC = dict(type='SeasonalNaive', period_days=SEASONAL_PERIOD_DAYS,
                     period_steps=SEASONAL_PERIOD, lookback_steps=SEASONAL_LOOKBACK)
