
Input Features (5 Pre-Outcome Predictors)

To prevent target leakage, post-outcome fields (actual_duration_days, percent_project_progress) and identifiers (project_id) are strictly excluded. Models predict the binary target high_risk_flag (0 = Low Risk, 1 = High Risk) using five pre-outcome project features:
• team_size_count (Numerical) - Active team members assigned to the project (1 to 33, Mean: 11.15, scaled via StandardScaler)
• requirement_changes_count (Numerical) - Cumulative scope/requirement changes logged (0 to 13, Mean: 5.03, scaled via StandardScaler)
• open_blockers_count (Numerical) - Active unresolved technical or operational blockers (0 to 15, Mean: 4.95, scaled via StandardScaler)
• planned_duration_days (Numerical) - Baseline planned timeline in days (40 to 1000, Mean: 181.30, scaled via StandardScaler)
• project_status (Categorical) - Current lifecycle state (inprogress, hold, completed, encoded via OneHotEncoder)

Target Variable

• high_risk_flag (Binary) - 1 = High Risk (66% of dataset), 0 = Low Risk (34% of dataset)