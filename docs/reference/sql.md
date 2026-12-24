# SQL

You can ask questions about a dataset or a plan in SQL. All of these use the same engine,
DataFusion.

| You want to query | Use |
|---|---|
| The labels of a dataset | [`Dataset.sql`][forebay.Dataset.sql] |
| The samples of a plan | [`PlanView.sql`][forebay.plan_view.PlanView.sql] |
| Tables of your own | [`forebay.sql.query`][forebay.sql.query] |

The `where` filters of a plan compile to SQL too.

::: forebay.sql
