
Input Features (5 Pre-Outcome Predictors)

To prevent target leakage, post-outcome fields (actual_duration_days, percent_project_progress) and identifiers (project_id) are strictly excluded. Models predict the binary target high_risk_flag (0 = Low Risk, 1 = High Risk) using:
• team_size_count (Numerical) — Active team members assigned to the project
• requirement_changes_count (Numerical) — Cumulative scope/requirement changes logged
• open_blockers_count (Numerical) — Active unresolved technical or operational blockers
• planned_duration_days (Numerical) — Baseline planned timeline in days
• project_status (Categorical) — Current lifecycle state (inprogress, hold, completed)