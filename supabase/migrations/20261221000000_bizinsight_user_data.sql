create table if not exists public.bi_datasets (
    id uuid primary key,
    owner_id uuid not null references auth.users (id) on delete cascade,
    filename text not null check (length(filename) between 1 and 255),
    storage_path text not null unique,
    sha256 text not null check (sha256 ~ '^[0-9a-f]{64}$'),
    file_size_bytes bigint not null check (file_size_bytes between 1 and 20971520),
    row_count integer not null check (row_count > 0),
    column_count integer not null check (column_count > 0),
    sheet_name text,
    table_name text not null check (table_name ~ '^dataset_[0-9a-f]{16}$'),
    created_at timestamptz not null default now(),
    constraint bi_datasets_id_owner_unique unique (id, owner_id),
    constraint bi_datasets_owner_table_unique unique (owner_id, table_name)
);

create index if not exists bi_datasets_owner_created_idx
    on public.bi_datasets (owner_id, created_at desc);

create table if not exists public.bi_analyses (
    dataset_id uuid primary key,
    owner_id uuid not null references auth.users (id) on delete cascade,
    profile jsonb not null,
    statistics jsonb not null,
    insights jsonb not null check (jsonb_typeof(insights) = 'array'),
    chart_metadata jsonb not null check (jsonb_typeof(chart_metadata) = 'array'),
    ai_status text not null check (ai_status in ('generated', 'unavailable', 'not_configured')),
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now(),
    constraint bi_analyses_dataset_owner_fk
        foreign key (dataset_id, owner_id)
        references public.bi_datasets (id, owner_id) on delete cascade
);

create table if not exists public.bi_question_history (
    id uuid primary key default gen_random_uuid(),
    owner_id uuid not null references auth.users (id) on delete cascade,
    dataset_id uuid,
    dataset_name text not null check (length(dataset_name) between 1 and 255),
    question text not null check (length(question) between 1 and 1000),
    sql text not null check (length(sql) between 1 and 20000),
    result jsonb not null check (jsonb_typeof(result) = 'array'),
    answer text not null check (length(answer) between 1 and 8000),
    explanation text check (explanation is null or length(explanation) <= 8000),
    generation_source text not null check (length(generation_source) between 1 and 100),
    status text not null check (status = 'success'),
    created_at timestamptz not null default now(),
    constraint bi_question_history_dataset_owner_fk
        foreign key (dataset_id, owner_id)
        references public.bi_datasets (id, owner_id) on delete cascade
);

create index if not exists bi_question_history_owner_created_idx
    on public.bi_question_history (owner_id, created_at desc);
create index if not exists bi_question_history_owner_dataset_created_idx
    on public.bi_question_history (owner_id, dataset_id, created_at desc);

alter table public.bi_datasets enable row level security;
alter table public.bi_analyses enable row level security;
alter table public.bi_question_history enable row level security;

revoke all on public.bi_datasets from anon, public;
revoke all on public.bi_analyses from anon, public;
revoke all on public.bi_question_history from anon, public;
grant select, insert, update, delete on public.bi_datasets to authenticated;
grant select, insert, update, delete on public.bi_analyses to authenticated;
grant select, insert, delete on public.bi_question_history to authenticated;

drop policy if exists "Users manage their own datasets" on public.bi_datasets;
create policy "Users manage their own datasets"
    on public.bi_datasets for all to authenticated
    using ((select auth.uid()) = owner_id)
    with check ((select auth.uid()) = owner_id);

drop policy if exists "Users manage their own analyses" on public.bi_analyses;
create policy "Users manage their own analyses"
    on public.bi_analyses for all to authenticated
    using ((select auth.uid()) = owner_id)
    with check ((select auth.uid()) = owner_id);

drop policy if exists "Users read their own question history" on public.bi_question_history;
create policy "Users read their own question history"
    on public.bi_question_history for select to authenticated
    using ((select auth.uid()) = owner_id);

drop policy if exists "Users save their own question history" on public.bi_question_history;
create policy "Users save their own question history"
    on public.bi_question_history for insert to authenticated
    with check ((select auth.uid()) = owner_id);

drop policy if exists "Users delete their own question history" on public.bi_question_history;
create policy "Users delete their own question history"
    on public.bi_question_history for delete to authenticated
    using ((select auth.uid()) = owner_id);

insert into storage.buckets (
    id,
    name,
    public,
    file_size_limit,
    allowed_mime_types
)
values (
    'bizinsight-datasets',
    'bizinsight-datasets',
    false,
    20971520,
    array[
        'text/csv',
        'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        'application/vnd.ms-excel'
    ]
)
on conflict (id) do update set
    name = excluded.name,
    public = false,
    file_size_limit = excluded.file_size_limit,
    allowed_mime_types = excluded.allowed_mime_types;

drop policy if exists "Users read their own BizInsight dataset files" on storage.objects;
create policy "Users read their own BizInsight dataset files"
    on storage.objects for select to authenticated
    using (
        bucket_id = 'bizinsight-datasets'
        and (storage.foldername(name))[1] = (select auth.uid())::text
    );

drop policy if exists "Users upload their own BizInsight dataset files" on storage.objects;
create policy "Users upload their own BizInsight dataset files"
    on storage.objects for insert to authenticated
    with check (
        bucket_id = 'bizinsight-datasets'
        and (storage.foldername(name))[1] = (select auth.uid())::text
    );

drop policy if exists "Users update their own BizInsight dataset files" on storage.objects;
create policy "Users update their own BizInsight dataset files"
    on storage.objects for update to authenticated
    using (
        bucket_id = 'bizinsight-datasets'
        and (storage.foldername(name))[1] = (select auth.uid())::text
    )
    with check (
        bucket_id = 'bizinsight-datasets'
        and (storage.foldername(name))[1] = (select auth.uid())::text
    );

drop policy if exists "Users delete their own BizInsight dataset files" on storage.objects;
create policy "Users delete their own BizInsight dataset files"
    on storage.objects for delete to authenticated
    using (
        bucket_id = 'bizinsight-datasets'
        and (storage.foldername(name))[1] = (select auth.uid())::text
    );
