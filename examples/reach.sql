-- Deleting the only way into a cycle must remove the whole cycle.
CREATE TABLE edge (a VARCHAR NOT NULL, b VARCHAR NOT NULL);
CREATE MATERIALIZED VIEW reach AS
  WITH RECURSIVE r(x, y) AS (
    SELECT a, b FROM edge
    UNION
    SELECT r.x, e.b FROM r JOIN edge e ON r.y = e.a
  ) SELECT x, y FROM r;
CREATE MATERIALIZED VIEW fan_out AS SELECT x, COUNT(*) AS n FROM reach GROUP BY x;
INSERT INTO edge VALUES ('A', 'B'), ('B', 'C'), ('C', 'B');
SELECT * FROM fan_out;
DELETE FROM edge WHERE a = 'A';
SELECT * FROM fan_out;
