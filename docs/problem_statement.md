Problem Statement


Problem

IT projects often fail due to unforeseen risks, leading to budget overruns and schedule delays.

Outcome

Build an interpretable Machine Learning decision-support prototype that predicts early project risk (high_risk_flag) in IT projects using structured project tracking data.

Existing Challenge

Project Managers typically track project details manually across disconnected files, including a RAID_Log (Risks, Assumptions, Issues, and Dependencies). During active delivery, if emerging risk indicators are missed or not mitigated in time, minor deviations escalate into schedule delays and budget overruns.

Proposed Solution

A supervised Machine Learning classification pipeline and interactive Streamlit dashboard were developed to assist Project Managers as an early-warning decision-support tool—flagging high-risk projects (1 = High Risk, 0 = Low Risk) before timelines or budgets slip.

Target Users

Project Managers and delivery teams (modeled on the operational workflow of Pinsout, Noida).

Expected Output

Given five standardized pre-outcome project inputs (team_size_count, requirement_changes_count, open_blockers_count, planned_duration_days, and project_status), the prototype outputs:
• Binary project risk classification (High Risk vs. Low Risk)
• Predicted risk probability score and ROC curve comparison across seven benchmarked classifiers

Project Scope

• Included: Processing structured project records (100 synthetic records), training and tuning seven classification models (CatBoost leading at 84% Accuracy and 0.88 F1-Score), and providing live risk predictions to support early intervention on scope changes, team sizing, open blockers, and timeline pressure.
• Excluded: Financial cost estimation, automated risk mitigation plans, and live API connectors.

Limitations

• Synthetic Dataset: Real-time historical project records were unavailable due to security and access constraints; therefore, a domain-guided synthetic dataset (100 rows) was generated for academic prototyping and testing.
• No Live Tool Integration: Direct API integration with Project Management tools (such as Jira or Trello) could not be implemented due to lack of sandbox/production access at Pinsout, Noida.