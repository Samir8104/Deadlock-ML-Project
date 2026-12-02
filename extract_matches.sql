INSTALL httpfs;
LOAD httpfs;
INSTALL ducklake;
LOAD ducklake;

ATTACH 'ducklake:https://data.deadlock-api.com/v1/catalog.ducklake' AS lake (
    READ_ONLY,
    DATA_PATH 'https://data.deadlock-api.com/v1/',
    OVERRIDE_DATA_PATH true
);
COPY (
    WITH players AS (
        SELECT
            match_id,
            start_time,
            CASE WHEN CAST(team AS VARCHAR) IN ('Team0', '0') THEN 0 ELSE 1 END AS side,
            CASE WHEN CAST(winning_team AS VARCHAR) IN ('Team0', '0') THEN 0 ELSE 1 END AS winner,
            COALESCE(NULLIF(pregame_hero_id, 0), NULLIF(hero_id, 0)) AS lineup_hero,
            pregame_hero_id IS NULL OR pregame_hero_id = 0 AS used_recorded_hero
        FROM lake.match_player_latest
        WHERE match_id >= 105000000 AND match_id < 105100000
            AND CAST(match_mode AS VARCHAR) IN ('Ranked', '4')
            AND CAST(game_mode AS VARCHAR) IN ('Normal', '1')
            AND CAST(match_outcome AS VARCHAR) IN ('TeamWin', '0')
            AND CAST(winning_team AS VARCHAR) IN ('Team0', 'Team1', '0', '1')
            AND CAST(team AS VARCHAR) IN ('Team0', 'Team1', '0', '1')
    )
    SELECT
        match_id,
        MIN(start_time) AS start_time,
        MIN(winner) AS winning_team,
        STRING_AGG(CAST(lineup_hero AS VARCHAR), '|' ORDER BY lineup_hero)
            FILTER (WHERE side = 0) AS team0_heroes,
        STRING_AGG(CAST(lineup_hero AS VARCHAR), '|' ORDER BY lineup_hero)
            FILTER (WHERE side = 1) AS team1_heroes,
        COUNT(*) FILTER (WHERE used_recorded_hero) AS fallback_hero_count
    FROM players
    GROUP BY match_id
    HAVING COUNT(*) = 12
        AND COUNT(*) FILTER (WHERE side = 0) = 6
        AND COUNT(*) FILTER (WHERE side = 1) = 6
        AND COUNT(DISTINCT lineup_hero) FILTER (WHERE side = 0) = 6
        AND COUNT(DISTINCT lineup_hero) FILTER (WHERE side = 1) = 6
        AND COUNT(DISTINCT winner) = 1
        AND COUNT(DISTINCT start_time) = 1
        AND COUNT(start_time) = 12
    ORDER BY start_time, match_id
    LIMIT 15000
) TO 'data/deadlock_matches.csv' (FORMAT CSV, HEADER);
