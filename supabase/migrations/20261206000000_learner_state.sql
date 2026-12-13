-- Learner data for signed-in readers: one row per user per synced browser key.
-- Guests never touch this table; their data stays in the browser.

create table if not exists public.learner_state (
  user_id uuid not null default auth.uid() references auth.users (id) on delete cascade,
  key text not null check (key in (
    'learn-ai-ml:read',
    'learn-ai-ml:last-visited',
    'learn-ai-ml:path-outcomes',
    'learn-ai-ml:roadmap:units',
    'learn-ai-ml:roadmap:links',
    'learn-ai-ml:study:v1',
    'learn-ai-ml:reading'
  )),
  value jsonb not null check (pg_column_size(value) <= 524288),
  updated_at timestamptz not null default now(),
  primary key (user_id, key)
);

create or replace function public.learner_state_touch()
returns trigger
language plpgsql
set search_path = ''
as $$
begin
  new.updated_at := now();
  return new;
end;
$$;

drop trigger if exists learner_state_touch on public.learner_state;
create trigger learner_state_touch
  before update on public.learner_state
  for each row execute function public.learner_state_touch();

alter table public.learner_state enable row level security;

drop policy if exists "Learners read their own state" on public.learner_state;
create policy "Learners read their own state" on public.learner_state
  for select to authenticated using ((select auth.uid()) = user_id);

drop policy if exists "Learners add their own state" on public.learner_state;
create policy "Learners add their own state" on public.learner_state
  for insert to authenticated with check ((select auth.uid()) = user_id);

drop policy if exists "Learners change their own state" on public.learner_state;
create policy "Learners change their own state" on public.learner_state
  for update to authenticated
  using ((select auth.uid()) = user_id)
  with check ((select auth.uid()) = user_id);

drop policy if exists "Learners delete their own state" on public.learner_state;
create policy "Learners delete their own state" on public.learner_state
  for delete to authenticated using ((select auth.uid()) = user_id);

revoke all on public.learner_state from anon;
grant select, insert, update, delete on public.learner_state to authenticated;
