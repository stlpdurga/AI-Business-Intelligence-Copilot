# BizInsight

**Ask questions. Get data-driven answers.**

BizInsight is an authenticated, multi-user Streamlit application for exploring CSV and Excel datasets with automatic insights, plain-English questions, safe SQL execution, and schema-driven charts. It includes a synthetic orders dataset and does not require business-specific columns.

## Business problem

Business users often need simple answers from tabular data but do not know SQL. AI Mode uses Google Gemini to generate schema-bound SQL when available, validates and executes it through the read-only SQLite workflow, and explains verified results. If Gemini is unavailable or its query cannot be safely executed, BizInsight tries its local SQL rules against the same schema. Demo Mode uses those deterministic rules directly and requires no Gemini API key.

## Features

- A deterministic rule-based demo mode that works without an API key and is explicitly labelled as demo mode.
- A local SQL fallback in AI Mode for provider failures, missing or rejected credentials, malformed responses, unsafe generated SQL, or query execution failures. The fallback runs only supported schema-derived queries and asks for clarification rather than inventing a metric.
- Dataset-aware AI analysis using the official `google-genai` SDK: Gemini generates SQL against the active schema, BizInsight validates and executes it locally, and Gemini receives a bounded profile and verified query results for a concise explanation.
- Bounded retries with exponential backoff and jitter for transient Gemini errors; invalid credentials and permanent request errors are not retried.
- SQLGlot parsing, one-query policy, table/column restrictions, blocked unsafe functions, query complexity bounds, and a maximum result size.
- SQLite read-only connections, an authorizer, and a query execution time budget.
- A reproducible 600-row synthetic dataset, dataset-appropriate profiling, grounded summaries, and suitable Plotly charts.
- CSV, XLSX, and XLS import with file-size, row-count, readability, and usable-table checks. Duplicate/blank headers are normalized, missing values are retained, and each upload is isolated in its own SQLite table.
- Dataset-specific profile, preview, missing-value and duplicate-row statistics, descriptive numeric statistics, and generated suggested questions.
- Automatically computes statistical, data-quality, outlier, category, trend, and correlation findings; Gemini adds concise explanations based on Python-calculated aggregate evidence only.
- Google, Microsoft, and GitHub sign-in through Supabase Auth. First-time provider sign-in creates an account.
- Private Supabase Storage for uploaded source files and owner-scoped Postgres records for profiles, statistics, generated insights, chart metadata, and successful question-answer history.
- User-specific Row Level Security policies, an authenticated private storage bucket, and a per-user local SQLite execution cache. One user's rows and files cannot be queried by another authenticated user.
- Searchable and filterable question history with saved-answer reopening, per-record deletion, and a confirmation-gated clear-all action.
- Generates up to 20 relevant suggested questions from the active dataset's inferred types, columns, and observed categorical values. Every suggestion is checked against local SQL rules and schema validation before display, so questions shown in AI Mode remain answerable if Gemini is unavailable; the list refreshes when the active dataset or mode changes.
- Schema-driven charts include date trends, category counts, numeric distributions, numeric relationships, and correlations where the data supports them.
- AI Mode and Demo Mode both show dataset-specific questions; clicking a suggestion submits it through that mode's query workflow.
- Pytest coverage for data setup, SQL restrictions, read-only execution, question execution, demo/AI response parsing, file validation, and summaries.

## Architecture

```mermaid
flowchart LR
    User[Business user] --> Auth[Supabase Auth<br/>Google, Microsoft, GitHub]
    Auth --> UI[Streamlit app]
    UI -->|user JWT + RLS| Cloud[(Supabase Postgres<br/>private Storage)]
    UI --> Provider{Query mode}
    Provider -->|Demo| Rules[Deterministic query rules]
    Provider -->|AI| GeminiSQL[Gemini SQL generation]
    GeminiSQL --> Validator[SQLGlot validation against active schema]
    Rules --> Validator
    Validator --> Executor[Read-only SQLite executor]
    DB[(Per-user SQLite cache)] --> Executor
    Executor --> ActualRows[Actual rows]
    ActualRows --> Analytics[Grounded insight + chart]
    ActualRows --> LLM[Gemini explanation<br/>bounded verified results]
    Analytics --> UI
    LLM --> UI
```

## Technology

Python 3.11+, Streamlit, Supabase Auth/Postgres/Storage, SQLite, pandas, Plotly, SQLGlot, Google Gen AI Python SDK, Node.js (for rebuilding the OAuth component), python-dotenv, Excel readers, and pytest.

## Project structure

```text
app.py
config.py
requirements.txt
README.md
src/
  analytics.py
  audit_logger.py
  chart_builder.py
  question_service.py
  data_loader.py
  dataset_profiler.py
  analysis_engine.py
  question_generator.py
  database.py
  cloud_store.py
  automatic_insights.py
  auth_component/
  llm_service.py
  query_executor.py
  schema_inspector.py
  sql_validator.py
tests/
scripts/
data/                 # Reserved for optional local data files
supabase/migrations/
```

## Windows setup (PowerShell)

1. Open this folder in VS Code and use **Python: Select Interpreter** to select Python 3.11 or newer.
2. Create and activate a virtual environment:

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks activation, use the environment's executable directly instead of changing system execution policy:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

3. Install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

4. Check the selected environment:

   ```powershell
   python .\scripts\validate_environment.py
   ```

5. Build the bundled sign-in component when changing its frontend code (the generated build is committed for deployment):

   ```powershell
   Set-Location .\src\auth_component\frontend
   npm install
   npm run build
   Set-Location ..\..\..
   ```

6. Configure Supabase as described below, then start the app:

   ```powershell
   streamlit run .\app.py
   ```

7. Run tests:

   ```powershell
   python -m pytest
   ```

On first sign-in, BizInsight creates a per-user SQLite cache under `~/.bizinsight/user-cache/`; it does not overwrite the existing project-root database. If local execution is blocked by an application-control policy or a native DLL failure, use an administrator-approved Python environment or a supported managed development environment. Do not disable security controls or download replacement DLLs from unofficial sources.

### Native DLL / Application Control troubleshooting

Validation in the current workspace found Python 3.13.12 and `pyarrow` 26.0.0. Streamlit's interactive DataFrame renderer attempts to import `pyarrow.lib`, and Windows reported `DLL load failed while importing lib: An Application Control policy has blocked this file.` The data-query path still works; the app falls back to showing the actual results as JSON when the interactive table cannot load. A grouped chart also rendered during the Streamlit app check. No package reinstall or security-policy change was attempted. Use an approved interpreter/environment, or ask the administrator to review the blocked module using the organization-approved process.

## AI configuration

Demo Mode requires no secrets or network access. Configure Google Gemini by copying the safe template to `.env`:

```powershell
Copy-Item .\.env.example .\.env
```

Edit `.env` locally and set `GOOGLE_API_KEY` to your Google AI Studio API key. Never paste it into chat or commit it.

The app loads `.env` from the project root with `python-dotenv`; a process-level `GOOGLE_API_KEY` takes precedence, and Streamlit secrets are a fallback. The sidebar identifies the key source without displaying the credential. `GEMINI_MODEL` is the initial configured model; it is not assumed to be available. `BI_GEMINI_TIMEOUT_SECONDS` optionally sets the Gemini request timeout (1-120 seconds; default 30). Automatic SDK retries are limited to transient timeout/server errors; authentication, model, quota, and rate-limit failures are not repeatedly retried. Use **Discover available Gemini text models** to query `client.models.list()` and show only returned identifiers advertising `generateContent` that are not image-, audio-, embedding-, or other non-text-specific models. The selector retains the exact identifier returned by Google. **Test Google Gemini connection** performs a real text-generation request using the selected model and reports success only if Gemini returns text. It distinguishes invalid credentials, unavailable models, quota/rate limits, and network failures without displaying provider response details or the key. Restart Streamlit after changing `.env` or process environment variables. Keep `.env` out of source control; `.gitignore` excludes it. `.env.example` contains placeholders only.

## Supabase Auth and hosted persistence

The app loads `SUPABASE_URL` and `SUPABASE_ANON_KEY` from top-level Streamlit secrets first, then falls back per setting to the process environment/project-root `.env`. It reads `SUPABASE_AUTH_REDIRECT_URL` the same way. It rejects missing/placeholders, insecure remote URLs, and service-role keys, and remains fail-closed until Supabase verifies the signed-in user. The setup page reports which setting is missing without printing credential values. If values are already in Streamlit Cloud, check that they are top-level entries for the correct app, then save and reboot; GitHub repository secrets are not automatically available to Streamlit.

### Configure the existing Supabase project

1. In the Supabase dashboard, select the existing project. Open **Project Settings → API** (or **Connect**) and copy the **Project URL** and the **publishable key** (`sb_publishable_...`) or legacy **anon/public key**. Do not copy a secret/service-role key.
2. Apply each unapplied migration in `supabase/migrations/` in filename order, using the Supabase SQL Editor or the Supabase CLI linked to this project. The first migration creates user-owned datasets, analyses, question history, RLS policies, and a private Storage bucket. The profile migration adds `bi_profiles`, backfills existing users, and adds owner-only policies; both use safe create-if-absent/backfill patterns and preserve existing rows.
3. Configure the provider callback URL shown on the Supabase provider page. It has this form:

   ```text
   https://<project-ref>.supabase.co/auth/v1/callback
   ```

   This is the identity-provider callback. Separately, under **Authentication → URL Configuration**, set **Site URL** to the full BizInsight app URL and add that exact URL to **Redirect URLs**. Add `http://localhost:8501/` for local development. Set `SUPABASE_AUTH_REDIRECT_URL` only when the automatic current-origin URL is not the exact allowed app URL.

### Configure Google OAuth

1. In Google Cloud Console, select or create the OAuth project and configure the OAuth consent screen/audience for the users you intend to allow.
2. Create an OAuth client ID with application type **Web application**. Add the BizInsight origin (scheme + host, no path) to **Authorized JavaScript origins**.
3. Add the Supabase callback URL above to **Authorized redirect URIs**.
4. In Supabase **Authentication → Providers → Google**, enable the provider and enter the Google client ID and client secret. In the consent configuration, keep the standard `openid`, `email`, and `profile` scopes.

### Configure Microsoft OAuth

1. In Microsoft Entra admin center, create an **App registration**. Select the intended supported account type: organization-only, any organizational directory, or organizational plus personal Microsoft accounts. That choice controls who can authenticate.
2. Add the Supabase callback URL above as a **Web** redirect URI. Create a client secret and copy its **Value** (not its secret ID).
3. In Supabase **Authentication → Providers → Azure**, enable the provider and enter the client ID and secret. BizInsight requests the required `email` scope.
4. Supabase defaults to the `common` tenant. If the registration is personal-Microsoft-only, set the provider tenant URL to `https://login.microsoftonline.com/consumers`; for an organization-only registration, set its tenant-specific URL.
5. Microsoft can return unverified email claims in some configurations. Configure the `xms_edov` optional claim as recommended by Supabase and do not use email as the account identifier. BizInsight keys ownership to the verified Supabase user UUID; it stores an email only when Supabase marks it confirmed.

### Configure GitHub OAuth

1. In GitHub **Settings → Developer settings → OAuth Apps**, create an OAuth App. Set its homepage URL to BizInsight and its **Authorization callback URL** to the Supabase callback above.
2. Generate a client secret.
3. In Supabase **Authentication → Providers → GitHub**, enable the provider and enter the GitHub client ID and client secret. Do not enable Device Flow.
4. GitHub users with private or unavailable email addresses can still sign in. The profile email is left blank unless Supabase marks it confirmed; user data remains owned by the Supabase user UUID.

### Configure local and Streamlit Cloud settings

For local development, add the following to the project-root `.env` (do not commit `.env`):

```dotenv
SUPABASE_URL=https://<project-ref>.supabase.co
SUPABASE_ANON_KEY=<publishable-or-anon-key>
SUPABASE_AUTH_REDIRECT_URL=http://localhost:8501/
```

For Streamlit Community Cloud, open the deployed app's **Manage app → Settings → Secrets**, paste TOML like this, save, and reboot the app:

```toml
SUPABASE_URL = "https://<project-ref>.supabase.co"
SUPABASE_ANON_KEY = "<publishable-or-anon-key>"
SUPABASE_AUTH_REDIRECT_URL = "https://<your-app>.streamlit.app/"
```

Do not add OAuth client secrets or a service-role key to Streamlit secrets, GitHub repository files, or frontend code. The provider client secrets belong only in the relevant Supabase Auth provider settings. GitHub repository secrets do not automatically become Streamlit Cloud secrets.

Uploaded files are stored in the private Supabase bucket under the authenticated user's UUID. Profiles, calculated statistics, insight narratives, chart metadata, and successful question answers are stored in owner-scoped Postgres rows. The app uses the user's access token for PostgREST and Storage requests so RLS remains active. A local cache is isolated by a one-way hash of the authenticated UUID. Question history can be searched, filtered, reopened, deleted individually, or cleared after explicit confirmation. No existing project-root SQLite database is migrated, deleted, or overwritten.

The browser stores the Supabase session using PKCE and submits only the access token to Streamlit; the refresh token remains in browser storage. The server verifies the token with Supabase before loading any user's data. OAuth provider secrets, live callback behavior, RLS isolation, and Streamlit Cloud deployment cannot be verified until the existing Supabase project, providers, migrations, and Streamlit Cloud secrets are configured.

The dashboard theme uses the reference palette (`#91B6F8`, `#B0D0F8`, `#C5E1FA`, `#B59BE4`, `#A386D9`, `#9270D2`), with white card surfaces and dark navy text.

The maximum query result size defaults to 1,000 rows and can be changed with `BI_MAX_RESULT_ROWS` (valid range: 1-10,000).

The app uses Google Gemini as its primary AI engine for SQL generation, result explanations, and automatic insight narratives. OAuth identity providers are separate from the AI provider.

AI Mode asks Gemini to generate one read-only SQL query using the active table schema and a bounded set of observed category values. BizInsight validates the generated SQL, executes it against the per-user SQLite cache, and displays the actual results. Gemini receives a bounded profile and query result rows for its optional explanation; the full uploaded dataset is not sent. Automatic insights are computed locally first; Gemini receives aggregate findings rather than raw sample rows. Sensitive-name result columns are excluded where possible. Use caution with sensitive or regulated datasets, since schema, observed category labels, bounded result data, and aggregate findings may be transmitted to Google.

## Sample questions

- What are the total sales?
- What is the total profit?
- Which category generated the highest profit?
- Which region has the highest sales?
- Compare sales across categories.
- Which customer segment is most profitable?
- What are the top five products by sales?
- Which orders made a loss?
- How do sales change over time?
- What is the average order value?
- Which category has the lowest profit margin?
- Show the ten highest-value orders.

Demo Mode is rule-based and intentionally limited to supported patterns. Suggested questions are derived from the active dataset's columns, data types, and observed category values, then filtered through the local SQL generator and SQL validator before display. AI Mode tries Gemini first and falls back to those same local rules; both modes execute the actual read-only query and show the SQL, execution status, result, and explanation. Numeric SQL conversion ignores blank or malformed values rather than treating them as zero. Unsupported or ambiguous questions receive a clarification instead of an invented answer. If a dataset cannot support ten distinct meaningful analyses, BizInsight states that limitation instead of padding the list with unsupported questions.

## Supported datasets

Upload CSV, XLSX, or XLS from the sidebar. Excel imports include a worksheet selector. Files are limited to 20 MB and 100,000 rows; XLSX and XLS support requires `openpyxl` and `xlrd`, installed through `requirements.txt`. No business-specific columns are required. Duplicate headers are made unique, blank headers get generated names, and missing values are reported rather than rejected. Source files are stored in the user's private Supabase bucket and locally cached in a user-isolated SQLite file for query execution. Raw sample rows are not sent to Gemini for SQL generation; the question, table and column schema, types, and bounded category labels may be sent. The optional explanation request may send a bounded profile and verified query results.

## Security and data handling

- Generated SQL is parsed, restricted to a single SELECT/UNION query, checked against the active dataset's table and columns, limited, and executed on a read-only SQLite connection with an authorizer and execution budget.
- Mutating statements, system/other tables, recursive CTEs, and known dangerous SQLite functions are rejected.
- All user data tables and private Storage objects use owner-based RLS policies; dataset/analysis/history relationships enforce matching owners.
- Gemini receives schema and bounded observed category labels for AI SQL generation. The explanation step may receive query result rows, with sensitive-name columns filtered where possible. Automatic insight narratives receive Python-calculated aggregate findings, not raw records. Do not upload data you are not authorized to store or process.
- The app requires configured Supabase project and provider settings for authentication. Review OAuth provider configuration, RLS policies, and Supabase retention settings before production use.

## Screenshots

Add genuine screenshots captured from a running local instance here. Do not use mock screenshots that imply a deployment.

## Limitations and next steps

- AI Mode requires a configured Google Gemini API key to generate SQL; the generated query must pass local validation before it can execute.
- The AI provider is optional and requires the user's own API key and network access.
- Gemini explanations depend on the configured model, account quota, and network access. AI Mode still shows the verified local result if explanation is unavailable; the app reports a connection test as successful only after a real text-generation response.
- Uploads are limited to 20 MB and 100,000 rows. CSV, XLSX, and XLS are implemented; other formats are not supported.
- Live OAuth, provider credentials, hosted database migrations, and Streamlit deployment cannot be verified without access to the user's Supabase and hosting configuration.

## Manager summary

This application lets an authenticated user profile a tabular dataset, ask a supported question, and inspect validated SQL, actual query results, automatic findings, and suitable charts. AI Mode uses Gemini for schema-aware SQL generation and grounded explanations; Demo Mode is deterministic and does not require a Gemini key. The built-in records are synthetic training data, not company results.
