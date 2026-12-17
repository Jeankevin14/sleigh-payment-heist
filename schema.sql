create table if not exists public.profiles (
  id uuid primary key references auth.users(id) on delete cascade,
  email text,
  role text not null default 'Fraud analyst');
create table if not exists public.cases (
  txn_id text primary key,
  status text not null default 'New',
  notes text not null default '',
  updated_by text,
  updated_at timestamptz default now());
create table if not exists public.alerts (
  txn_id text primary key,
  data jsonb not null,
  created_at timestamptz default now());

create or replace function public.new_user() returns trigger
language plpgsql security definer set search_path = '' as $$
begin
  insert into public.profiles (id, email) values (new.id, new.email);
  return new;
end $$;
drop trigger if exists on_new_user on auth.users;
create trigger on_new_user after insert on auth.users
  for each row execute function public.new_user();
insert into public.profiles (id, email)
  select id, email from auth.users on conflict do nothing;

create or replace function public.stamp() returns trigger
language plpgsql set search_path = '' as $$
begin
  new.updated_by := auth.email();
  new.updated_at := now();
  return new;
end $$;
drop trigger if exists stamp_case on public.cases;
create trigger stamp_case before insert or update on public.cases
  for each row execute function public.stamp();

create or replace function public.is_admin() returns boolean
language sql security definer stable set search_path = '' as
$$ select exists(select 1 from public.profiles where id = auth.uid() and role = 'Admin') $$;

alter table public.profiles enable row level security;
alter table public.cases enable row level security;
alter table public.alerts enable row level security;

grant select on public.profiles to authenticated;
grant select, insert, update on public.cases to authenticated;
grant select, insert on public.alerts to authenticated;

drop policy if exists p_read on public.profiles;
create policy p_read on public.profiles for select to authenticated
  using (id = auth.uid() or public.is_admin());
drop policy if exists c_all on public.cases;
create policy c_all on public.cases for all to authenticated using (true) with check (true);
drop policy if exists a_read on public.alerts;
create policy a_read on public.alerts for select to authenticated using (true);
drop policy if exists a_add on public.alerts;
create policy a_add on public.alerts for insert to authenticated with check (true);