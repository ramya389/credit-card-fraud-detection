-- name: class_balance
SELECT Class,
       COUNT(*)                                          AS n,
       ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM transactions), 4) AS pct
FROM transactions GROUP BY Class;

-- name: fraud_by_hour
SELECT CAST(Time / 3600 AS INTEGER) % 24 AS hour_of_day,
       COUNT(*)                          AS txns,
       SUM(Class)                        AS frauds,
       ROUND(100.0 * SUM(Class) / COUNT(*), 4) AS fraud_rate_pct
FROM transactions
GROUP BY hour_of_day
ORDER BY hour_of_day;

-- name: fraud_by_amount_bucket
SELECT CASE WHEN Amount < 10   THEN '1) < 10'
            WHEN Amount < 100  THEN '2) 10-100'
            WHEN Amount < 500  THEN '3) 100-500'
            WHEN Amount < 1000 THEN '4) 500-1000'
            ELSE                    '5) 1000+' END AS amount_bucket,
       COUNT(*)   AS txns,
       SUM(Class) AS frauds,
       ROUND(100.0 * SUM(Class) / COUNT(*), 4) AS fraud_rate_pct,
       ROUND(AVG(Amount), 2) AS avg_amount
FROM transactions
GROUP BY amount_bucket
ORDER BY amount_bucket;

-- name: amount_stats_by_class
SELECT Class, ROUND(AVG(Amount),2) AS avg_amt, ROUND(MAX(Amount),2) AS max_amt,
       ROUND(SUM(Amount),2) AS total_amt
FROM transactions GROUP BY Class;

-- name: training_data
SELECT * FROM transactions ORDER BY Time;
