create or replace table site_success_{{ set }}_feats as -- noqa

with labels as materialized (
    {% if (set == 'train') and (subsample > 0) %} -- noqa
    select * from site_success_{{ set }} using sample {{ subsample }} -- noqa
    {% else %}
    select * from site_success_{{ set }} -- noqa
    {% endif %}
),

-- ------------------------------------------------------------
-- Facility static attributes
-- ------------------------------------------------------------
facility_static as materialized (
    select
        f.facility_id,
        f.country,
        f.state,
        f.city,
        case when f.country in ('US', 'United States') then 1 else 0 end as in_us
    from facilities as f
),

-- ------------------------------------------------------------
-- Trial-level success proxy (primary outcome p<=0.05)
-- ------------------------------------------------------------
primary_p as materialized (
    select
        oa.nct_id,
        min(oa.p_value) as min_primary_p_value
    from outcome_analyses as oa
    left join outcomes as o
        on oa.outcome_id = o.id
    where
        o.outcome_type = 'Primary'
        and (oa.p_value_modifier is null or oa.p_value_modifier != '>')
        and oa.p_value between 0 and 1
    group by oa.nct_id
),
nct_success as materialized (
    select
        nct_id,
        case when min_primary_p_value <= 0.05 then 1 else 0 end as is_success
    from primary_p
),

-- ------------------------------------------------------------
-- Historical trial set per facility_id and label timestamp
-- ------------------------------------------------------------
history_trials as materialized (
    select distinct
        l.facility_id,
        l.timestamp,
        fs.nct_id
    from labels as l
    join facilities_studies as fs
        on
            l.facility_id = fs.facility_id
            and fs.date < l.timestamp
),

-- counts
num_trials_conducted as materialized (
    select facility_id, timestamp, count(distinct nct_id) as num_trials_conducted
    from history_trials
    group by facility_id, timestamp
),
num_conditions_conducted as materialized (
    select
        h.facility_id,
        h.timestamp,
        count(distinct cs.condition_id) as num_conditions_conducted
    from history_trials as h
    left join conditions_studies as cs
        on h.nct_id = cs.nct_id
    group by h.facility_id, h.timestamp
),
num_interventions_conducted as materialized (
    select
        h.facility_id,
        h.timestamp,
        count(distinct ists.intervention_id) as num_interventions_conducted
    from history_trials as h
    left join interventions_studies as ists
        on h.nct_id = ists.nct_id
    group by h.facility_id, h.timestamp
),
num_sponsors_conducted as materialized (
    select
        h.facility_id,
        h.timestamp,
        count(distinct ss.sponsor_id) as num_sponsors_conducted
    from history_trials as h
    left join sponsors_studies as ss
        on h.nct_id = ss.nct_id
    group by h.facility_id, h.timestamp
),

-- phase counts
phase_counts as materialized (
    select
        h.facility_id,
        h.timestamp,
        sum(case when s.phase is not null and s.phase like '%1%' then 1 else 0 end) as num_phase1,
        sum(case when s.phase is not null and s.phase like '%2%' then 1 else 0 end) as num_phase2,
        sum(case when s.phase is not null and s.phase like '%3%' then 1 else 0 end) as num_phase3,
        sum(case when s.phase is not null and s.phase like '%4%' then 1 else 0 end) as num_phase4
    from history_trials as h
    left join studies as s
        on h.nct_id = s.nct_id
    group by h.facility_id, h.timestamp
),

-- historical success rate across historical trials at this facility
avg_history_success_rate as materialized (
    select
        h.facility_id,
        h.timestamp,
        coalesce(avg(ns.is_success), 0) as avg_history_success_rate
    from history_trials as h
    left join nct_success as ns
        on h.nct_id = ns.nct_id
    group by h.facility_id, h.timestamp
),

-- adverse events (serious + deaths)
avg_history_adverse_events as materialized (
    select
        h.facility_id,
        h.timestamp,
        coalesce(avg(nct_events.total_subjects_affected), 0) as avg_history_adverse_events
    from history_trials as h
    left join (
        select
            nct_id,
            sum(subjects_affected) as total_subjects_affected
        from reported_event_totals
        where
            event_type in ('serious', 'deaths')
            and subjects_affected is not null
        group by nct_id
    ) as nct_events
        on h.nct_id = nct_events.nct_id
    group by h.facility_id, h.timestamp
),

-- enrollment stats + operation / recency
enrollment_stats as materialized (
    select
        h.facility_id,
        h.timestamp,
        max(s.enrollment) as max_historical_trial_enrollment,
        avg(s.enrollment) as avg_historical_trial_enrollment,
        -- operation years: max(start_date).year - min(start_date).year
        (date_part('year', max(s.start_date)) - date_part('year', min(s.start_date))) as operation_years,
        (date_part('year', h.timestamp) - date_part('year', max(s.start_date))) as years_since_last_trial_facility
    from history_trials as h
    left join studies as s
        on h.nct_id = s.nct_id
    group by h.facility_id, h.timestamp
),

-- multi-center trial stats
nct_num_facilities as materialized (
    select
        nct_id,
        count(distinct facility_id) as num_facilities
    from facilities_studies
    group by nct_id
),
multicenter_stats as materialized (
    select
        h.facility_id,
        h.timestamp,
        case
            when count(*) = 0 then 0
            when min(nnf.num_facilities) > 1 then 1
            else 0
        end as in_multi_center_trial,
        coalesce(sum(case when nnf.num_facilities > 1 then 1 else 0 end), 0) as num_multi_center_trial
    from history_trials as h
    left join nct_num_facilities as nnf
        on h.nct_id = nnf.nct_id
    group by h.facility_id, h.timestamp
)

select
    labels.facility_id,
    labels.timestamp,
    {% if set != 'test' +%} -- noqa
        labels.success_rate as success_rate,
    {% endif %}

    facility_static.* exclude (facility_id),

    coalesce(num_trials_conducted.num_trials_conducted, 0) as num_trials_conducted,
    coalesce(num_conditions_conducted.num_conditions_conducted, 0) as num_conditions_conducted,
    coalesce(num_interventions_conducted.num_interventions_conducted, 0) as num_interventions_conducted,
    coalesce(num_sponsors_conducted.num_sponsors_conducted, 0) as num_sponsors_conducted,

    coalesce(phase_counts.num_phase1, 0) as num_phase1,
    coalesce(phase_counts.num_phase2, 0) as num_phase2,
    coalesce(phase_counts.num_phase3, 0) as num_phase3,
    coalesce(phase_counts.num_phase4, 0) as num_phase4,

    coalesce(avg_history_success_rate.avg_history_success_rate, 0) as avg_history_success_rate,
    coalesce(avg_history_adverse_events.avg_history_adverse_events, 0) as avg_history_adverse_events,

    coalesce(enrollment_stats.max_historical_trial_enrollment, 0) as max_historical_trial_enrollment,
    coalesce(enrollment_stats.avg_historical_trial_enrollment, 0) as avg_historical_trial_enrollment,
    coalesce(enrollment_stats.operation_years, 0) as operation_years,
    coalesce(enrollment_stats.years_since_last_trial_facility, 0) as years_since_last_trial_facility,

    coalesce(multicenter_stats.in_multi_center_trial, 0) as in_multi_center_trial,
    coalesce(multicenter_stats.num_multi_center_trial, 0) as num_multi_center_trial

from labels
left join facility_static
    on labels.facility_id = facility_static.facility_id
left join num_trials_conducted
    on labels.facility_id = num_trials_conducted.facility_id
    and labels.timestamp = num_trials_conducted.timestamp
left join num_conditions_conducted
    on labels.facility_id = num_conditions_conducted.facility_id
    and labels.timestamp = num_conditions_conducted.timestamp
left join num_interventions_conducted
    on labels.facility_id = num_interventions_conducted.facility_id
    and labels.timestamp = num_interventions_conducted.timestamp
left join num_sponsors_conducted
    on labels.facility_id = num_sponsors_conducted.facility_id
    and labels.timestamp = num_sponsors_conducted.timestamp
left join phase_counts
    on labels.facility_id = phase_counts.facility_id
    and labels.timestamp = phase_counts.timestamp
left join avg_history_success_rate
    on labels.facility_id = avg_history_success_rate.facility_id
    and labels.timestamp = avg_history_success_rate.timestamp
left join avg_history_adverse_events
    on labels.facility_id = avg_history_adverse_events.facility_id
    and labels.timestamp = avg_history_adverse_events.timestamp
left join enrollment_stats
    on labels.facility_id = enrollment_stats.facility_id
    and labels.timestamp = enrollment_stats.timestamp
left join multicenter_stats
    on labels.facility_id = multicenter_stats.facility_id
    and labels.timestamp = multicenter_stats.timestamp
;
