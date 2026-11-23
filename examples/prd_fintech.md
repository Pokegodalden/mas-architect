# PRD: LedgerFlow — Multi-Tenant SMB Invoicing & Payments Platform

## Problem
Small businesses waste 6+ hours/week reconciling invoices, Stripe payouts, and tax categories across disconnected tools.

## Target Users
- Freelancers and agencies (1–20 people)
- Bookkeepers managing multiple client workspaces

## Goals
- Cut monthly reconciliation time by 70%
- Achieve 99.95% uptime for webhook ingestion and payment status sync

## Functional Requirements
- Multi-tenant authentication with SSO and role-based access control (owner, accountant, viewer)
- Frontend web dashboard in TypeScript / React for creating and sending invoices
- Backend REST API in Python (FastAPI) backed by PostgreSQL
- Stripe payments, subscriptions, and automated dunning emails
- Real-time notifications and webhook integrations with QuickBooks/Xero
- Admin panel for support and audit logs
- Containerised Docker + Kubernetes deployment with CI/CD

## Non-Functional Requirements
- PCI-DSS and SOC2 compliance for all payment and PII flows
- Comprehensive automated unit, integration, and contract test suite (OpenAPI)
- Strict audit trail on every financial ledger mutation

## Out of Scope
- Payroll processing
- Native iOS/Android mobile apps in v1

## Acceptance Criteria
- Every API endpoint passes OpenAPI contract tests and RBAC authorization tests
- Stripe webhook replay is idempotent under duplicate delivery
- Zero high/critical security findings before production deploy
