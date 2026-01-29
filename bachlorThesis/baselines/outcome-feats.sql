create or replace table study_outcome_{{ set }}_feats as -- noqa

with labels as materialized (
    {% if (set == 'train') and (subsample > 0) %} -- noqa
    select * from study_outcome_{{ set }} using sample {{ subsample }} -- noqa
    {% else %}
    select * from study_outcome_{{ set }} -- noqa
    {% endif %}
),

-- ------------------------------------------------------------
-- Base per-study features (static attributes + simple derived)
-- ------------------------------------------------------------
base_study as materialized (
    select
        s.nct_id,
        -- study type flags
        case when s.study_type in ('Observational', 'Observational [Patient Registry]') then 1 else 0 end
            as is_observational,
        case when s.study_type = 'Interventional' then 1 else 0 end as is_interventional,
        case when s.study_type = 'Expanded Access' then 1 else 0 end as is_expanded_access,

        -- phase flags (string contains 'Phase X')
        case when s.phase is not null and s.phase like '%Phase 1%' then 1 else 0 end as is_phase_1,
        case when s.phase is not null and s.phase like '%Phase 2%' then 1 else 0 end as is_phase_2,
        case when s.phase is not null and s.phase like '%Phase 3%' then 1 else 0 end as is_phase_3,
        case when s.phase is not null and s.phase like '%Phase 4%' then 1 else 0 end as is_phase_4,

        s.enrollment,
        s.number_of_arms,
        s.number_of_groups,
        s.has_dmc,
        s.is_fda_regulated_drug,
        s.is_fda_regulated_device,
        s.is_unapproved_device,
        s.is_ppsd,
        s.is_us_export,
        s.biospec_retention,
        s.plan_to_share_ipd,

        -- lightweight text-length proxies
        array_length(str_split(coalesce(s.brief_title, ''), ' ')) as num_of_words_trial_title,
        array_length(str_split(coalesce(s.official_title, ''), ' ')) as num_of_words_trial_description
    from studies as s
),

-- ------------------------------------------------------------
-- Design features
-- ------------------------------------------------------------
design_feats as materialized (
    select
        d.nct_id,
        case when d.allocation = 'Randomized' then 1 else 0 end as is_randomized,

        case when d.intervention_model = 'Parallel Assignment' then 1 else 0 end as is_parallel_assignment,
        case when d.intervention_model = 'Single Group Assignment' then 1 else 0 end as is_single_group_assignment,
        case when d.intervention_model = 'Crossover Assignment' then 1 else 0 end as is_crossover_assignment,
        case when d.intervention_model = 'Factorial Assignment' then 1 else 0 end as is_factorial_assignment,
        case when d.intervention_model = 'Sequential Assignment' then 1 else 0 end as is_sequential_assignment,

        case when d.masking = 'Single' then 1 else 0 end as is_single_masking,
        case when d.masking = 'Double' then 1 else 0 end as is_double_masking,
        case when d.masking = 'Triple' then 1 else 0 end as is_triple_masking,
        case when d.masking = 'Quadruple' then 1 else 0 end as is_quadruple_masking,
        case when d.masking = 'None (Open Label)' then 1 else 0 end as is_no_masking,

        d.primary_purpose,
        d.subject_masked,
        d.caregiver_masked,
        d.investigator_masked,
        d.outcomes_assessor_masked
    from designs as d
),

-- ------------------------------------------------------------
-- Eligibility features
-- ------------------------------------------------------------
elig_parsed as materialized (
    select
        e.nct_id,
        e.sampling_method,
        e.gender,
        e.healthy_volunteers,

        -- parse '18 Years' style strings; otherwise -1
        case
            when e.minimum_age is not null and e.minimum_age like '%Years%' then
                try_cast(trim(split_part(e.minimum_age, 'Years', 1)) as integer)
            else -1
        end as minimum_age_years,
        case
            when e.maximum_age is not null and e.maximum_age like '%Years%' then
                try_cast(trim(split_part(e.maximum_age, 'Years', 1)) as integer)
            else -1
        end as maximum_age_years,

        array_length(str_split(coalesce(e.criteria, ''), ' ')) as num_of_words_eligibility_criteria
    from eligibilities as e
),
elig_feats as materialized (
    select
        nct_id,
        case when sampling_method = 'Non-Probability Sample' then 1 else 0 end as is_non_probability_sample,
        case when gender = 'Female' then 1 else 0 end as is_female_only,
        case when gender = 'Male' then 1 else 0 end as is_male_only,
        case when healthy_volunteers = 'Accepts Healthy Volunteers' then 1 else 0 end as accept_healthy_volunteer,
        case when minimum_age_years >= 60 then 1 else 0 end as is_min_age_ge_60,
        case when maximum_age_years >= 0 and minimum_age_years >= 0 then (maximum_age_years - minimum_age_years) else -1 end
            as age_range,
        num_of_words_eligibility_criteria
    from elig_parsed
),

-- ------------------------------------------------------------
-- Count outcomes per trial
-- ------------------------------------------------------------
outcome_counts as materialized (
    select
        nct_id,
        count(*) as num_outcomes
    from outcomes
    group by nct_id
),

-- ------------------------------------------------------------
-- Is trial in US (any facility in US)
-- ------------------------------------------------------------
nct_in_us as materialized (
    select
        fs.nct_id,
        max(case when f.country in ('US', 'United States') then 1 else 0 end) as in_us
    from facilities_studies as fs
    left join facilities as f
        on fs.facility_id = f.facility_id
    group by fs.nct_id
),

-- ------------------------------------------------------------
-- Define trial-level success from outcome analyses (primary only)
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
-- Helper: per-label entity sets
-- ------------------------------------------------------------
label_interventions as materialized (
    select distinct l.nct_id, l.timestamp, t.intervention_id
    from labels as l
    join interventions_studies as t
        on l.nct_id = t.nct_id
),
label_conditions as materialized (
    select distinct l.nct_id, l.timestamp, t.condition_id
    from labels as l
    join conditions_studies as t
        on l.nct_id = t.nct_id
),
label_sponsors as materialized (
    select distinct l.nct_id, l.timestamp, t.sponsor_id
    from labels as l
    join sponsors_studies as t
        on l.nct_id = t.nct_id
),
label_facilities as materialized (
    select distinct l.nct_id, l.timestamp, t.facility_id
    from labels as l
    join facilities_studies as t
        on l.nct_id = t.nct_id
),

-- ------------------------------------------------------------
-- History counts: average number of past trials per related entity
-- (matches the spirit of the notebook's mean-of-counts)
-- ------------------------------------------------------------
num_history_intervention as materialized (
    select
        l.nct_id,
        l.timestamp,
        coalesce(avg(cnt), 0) as num_history_intervention
    from (
        select
            li.nct_id,
            li.timestamp,
            li.intervention_id,
            count(distinct t.nct_id) as cnt
        from label_interventions as li
        left join interventions_studies as t
            on
                t.intervention_id = li.intervention_id
                and t.date < li.timestamp
        group by li.nct_id, li.timestamp, li.intervention_id
    ) as l
    group by l.nct_id, l.timestamp
),
num_history_condition as materialized (
    select
        l.nct_id,
        l.timestamp,
        coalesce(avg(cnt), 0) as num_history_condition
    from (
        select
            lc.nct_id,
            lc.timestamp,
            lc.condition_id,
            count(distinct t.nct_id) as cnt
        from label_conditions as lc
        left join conditions_studies as t
            on
                t.condition_id = lc.condition_id
                and t.date < lc.timestamp
        group by lc.nct_id, lc.timestamp, lc.condition_id
    ) as l
    group by l.nct_id, l.timestamp
),
num_history_sponsor as materialized (
    select
        l.nct_id,
        l.timestamp,
        coalesce(avg(cnt), 0) as num_history_sponsor
    from (
        select
            ls.nct_id,
            ls.timestamp,
            ls.sponsor_id,
            count(distinct t.nct_id) as cnt
        from label_sponsors as ls
        left join sponsors_studies as t
            on
                t.sponsor_id = ls.sponsor_id
                and t.date < ls.timestamp
        group by ls.nct_id, ls.timestamp, ls.sponsor_id
    ) as l
    group by l.nct_id, l.timestamp
),
num_history_facility as materialized (
    select
        l.nct_id,
        l.timestamp,
        coalesce(avg(cnt), 0) as num_history_facility
    from (
        select
            lf.nct_id,
            lf.timestamp,
            lf.facility_id,
            count(distinct t.nct_id) as cnt
        from label_facilities as lf
        left join facilities_studies as t
            on
                t.facility_id = lf.facility_id
                and t.date < lf.timestamp
        group by lf.nct_id, lf.timestamp, lf.facility_id
    ) as l
    group by l.nct_id, l.timestamp
),

-- ------------------------------------------------------------
-- History success rates: union historical trials across entities, then avg success
-- ------------------------------------------------------------
hist_trials_by_facility as materialized (
    select distinct
        lf.nct_id,
        lf.timestamp,
        t.nct_id as hist_nct_id
    from label_facilities as lf
    join facilities_studies as t
        on t.facility_id = lf.facility_id
        and t.date < lf.timestamp
),
hist_trials_by_sponsor as materialized (
    select distinct
        ls.nct_id,
        ls.timestamp,
        t.nct_id as hist_nct_id
    from label_sponsors as ls
    join sponsors_studies as t
        on t.sponsor_id = ls.sponsor_id
        and t.date < ls.timestamp
),
hist_trials_by_condition as materialized (
    select distinct
        lc.nct_id,
        lc.timestamp,
        t.nct_id as hist_nct_id
    from label_conditions as lc
    join conditions_studies as t
        on t.condition_id = lc.condition_id
        and t.date < lc.timestamp
),
hist_trials_by_intervention as materialized (
    select distinct
        li.nct_id,
        li.timestamp,
        t.nct_id as hist_nct_id
    from label_interventions as li
    join interventions_studies as t
        on t.intervention_id = li.intervention_id
        and t.date < li.timestamp
),

history_success_rate_facility as materialized (
    select
        h.nct_id,
        h.timestamp,
        coalesce(avg(s.is_success), 0) as history_success_rate_facility
    from hist_trials_by_facility as h
    left join nct_success as s
        on h.hist_nct_id = s.nct_id
    group by h.nct_id, h.timestamp
),
history_success_rate_sponsor as materialized (
    select
        h.nct_id,
        h.timestamp,
        coalesce(avg(s.is_success), 0) as history_success_rate_sponsor
    from hist_trials_by_sponsor as h
    left join nct_success as s
        on h.hist_nct_id = s.nct_id
    group by h.nct_id, h.timestamp
),
history_success_rate_condition as materialized (
    select
        h.nct_id,
        h.timestamp,
        coalesce(avg(s.is_success), 0) as history_success_rate_condition
    from hist_trials_by_condition as h
    left join nct_success as s
        on h.hist_nct_id = s.nct_id
    group by h.nct_id, h.timestamp
),
history_success_rate_intervention as materialized (
    select
        h.nct_id,
        h.timestamp,
        coalesce(avg(s.is_success), 0) as history_success_rate_intervention
    from hist_trials_by_intervention as h
    left join nct_success as s
        on h.hist_nct_id = s.nct_id
    group by h.nct_id, h.timestamp
)

select
    labels.nct_id,
    labels.timestamp,
    {% if set != 'test' +%} -- noqa
        labels.outcome as outcome,
    {% endif %}

    -- static/base
    base_study.* exclude (nct_id),
    design_feats.* exclude (nct_id),
    elig_feats.* exclude (nct_id),
    coalesce(outcome_counts.num_outcomes, 0) as num_outcomes,
    coalesce(nct_in_us.in_us, 0) as in_us,

    -- history volume
    num_history_intervention.num_history_intervention,
    num_history_condition.num_history_condition,
    num_history_sponsor.num_history_sponsor,
    num_history_facility.num_history_facility,

    -- history success
    history_success_rate_facility.history_success_rate_facility,
    history_success_rate_sponsor.history_success_rate_sponsor,
    history_success_rate_condition.history_success_rate_condition,
    history_success_rate_intervention.history_success_rate_intervention

from labels
left join base_study
    on labels.nct_id = base_study.nct_id
left join design_feats
    on labels.nct_id = design_feats.nct_id
left join elig_feats
    on labels.nct_id = elig_feats.nct_id
left join outcome_counts
    on labels.nct_id = outcome_counts.nct_id
left join nct_in_us
    on labels.nct_id = nct_in_us.nct_id
left join num_history_intervention
    on labels.nct_id = num_history_intervention.nct_id
    and labels.timestamp = num_history_intervention.timestamp
left join num_history_condition
    on labels.nct_id = num_history_condition.nct_id
    and labels.timestamp = num_history_condition.timestamp
left join num_history_sponsor
    on labels.nct_id = num_history_sponsor.nct_id
    and labels.timestamp = num_history_sponsor.timestamp
left join num_history_facility
    on labels.nct_id = num_history_facility.nct_id
    and labels.timestamp = num_history_facility.timestamp
left join history_success_rate_facility
    on labels.nct_id = history_success_rate_facility.nct_id
    and labels.timestamp = history_success_rate_facility.timestamp
left join history_success_rate_sponsor
    on labels.nct_id = history_success_rate_sponsor.nct_id
    and labels.timestamp = history_success_rate_sponsor.timestamp
left join history_success_rate_condition
    on labels.nct_id = history_success_rate_condition.nct_id
    and labels.timestamp = history_success_rate_condition.timestamp
left join history_success_rate_intervention
    on labels.nct_id = history_success_rate_intervention.nct_id
    and labels.timestamp = history_success_rate_intervention.timestamp
;
