# The first dataset - credit_score
#python3 src/trainer.py --dataset data/credit_score.csv --label DEFAULT --feature CREDIT_SCORE --feature INCOME --feature SAVINGS --feature DEBT --feature R_CLOTHING_INCOME --feature R_EDUCATION_INCOME --feature R_ENTERTAINMENT_INCOME --feature R_FINES_INCOME --feature R_GAMBLING_INCOME --feature R_GROCERIES_INCOME --feature R_HEALTH_INCOME --feature R_HOUSING_INCOME --feature R_TAX_INCOME --feature R_TRAVEL_INCOME --feature R_UTILITIES_INCOME --feature R_EXPENDITURE_INCOME

# The second dataset - us_company
#python3 src/trainer.py --dataset data/us_company_data_clean_labelled.csv --label conclusion --feature operating_margin_ttm --feature pe_ratio_ttm --feature pb_ratio --feature debt_ratio --feature marketcap --feature "price (USD)" --feature earnings_ttm --feature cash_on_hand --feature total_assets --feature total_debt --feature employees_count --feature dividend_yield_ttm

#python3 src/trainer.py --dataset data/us_company_data_clean_labelled.csv --label conclusion --feature pe_ratio_ttm --feature pb_ratio --feature debt_ratio --feature buy --feature hold --feature sell

# The third dataset - human_activity
python3 src/trainer.py --dataset data/human_activity_labelled.csv --label class --feature "32_hu1" --feature "32_hu2" --feature "32_hu3" --feature "32_hu4" --feature "32_hu5" --feature "32_hu6" --feature "32_hu7"