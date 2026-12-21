create table if not exists public.bi_profiles (
    user_id uuid primary key references auth.users (id) on delete cascade,
    email text check (email is null or length(email) <= 320),
    email_verified boolean not null default false check (email is not null or not email_verified),
    display_name text check (display_name is null or length(display_name) <= 255),
    avatar_url text check (
        avatar_url is null
        or (
            length(avatar_url) <= 2048
            and avatar_url ~ '^https://[^[:space:]]+$'
        )
    ),
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

alter table public.bi_profiles enable row level security;

revoke all on public.bi_profiles from anon, public;
grant select, insert, update on public.bi_profiles to authenticated;

drop policy if exists "Users read their own BizInsight profile" on public.bi_profiles;
create policy "Users read their own BizInsight profile"
    on public.bi_profiles for select to authenticated
    using ((select auth.uid()) = user_id);

drop policy if exists "Users create their own BizInsight profile" on public.bi_profiles;
create policy "Users create their own BizInsight profile"
    on public.bi_profiles for insert to authenticated
    with check ((select auth.uid()) = user_id);

drop policy if exists "Users update their own BizInsight profile" on public.bi_profiles;
create policy "Users update their own BizInsight profile"
    on public.bi_profiles for update to authenticated
    using ((select auth.uid()) = user_id)
    with check ((select auth.uid()) = user_id);

insert into public.bi_profiles (
    user_id,
    email,
    email_verified,
    display_name,
    avatar_url
)
select
    id,
    case when email_confirmed_at is not null then email else null end,
    email_confirmed_at is not null,
    left(coalesce(
        nullif(raw_user_meta_data ->> 'full_name', ''),
        nullif(raw_user_meta_data ->> 'name', ''),
        nullif(raw_user_meta_data ->> 'preferred_username', '')
    ), 255),
    case
        when coalesce(
            nullif(raw_user_meta_data ->> 'avatar_url', ''),
            nullif(raw_user_meta_data ->> 'picture', '')
        ) ~ '^https://[^[:space:]]+$'
        and length(coalesce(
            nullif(raw_user_meta_data ->> 'avatar_url', ''),
            nullif(raw_user_meta_data ->> 'picture', '')
        )) <= 2048
        then coalesce(
            nullif(raw_user_meta_data ->> 'avatar_url', ''),
            nullif(raw_user_meta_data ->> 'picture', '')
        )
        else null
    end
from auth.users
on conflict (user_id) do nothing;
