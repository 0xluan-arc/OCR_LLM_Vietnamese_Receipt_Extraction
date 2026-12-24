-- ============================================================================
-- T-SQL KHỞI TẠO CƠ SỞ DỮ LIỆU MICROSOFT SQL SERVER (SSMS)
-- Hệ thống Quản lý Chi tiêu tích hợp VietReceipt AI (Phân quyền Admin / User)
-- ============================================================================

IF DB_ID(N'VietReceiptExpenseDB') IS NULL
BEGIN
    CREATE DATABASE [VietReceiptExpenseDB];
END
GO

USE [VietReceiptExpenseDB];
GO

IF OBJECT_ID(N'dbo.users', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.users (
        id            INT IDENTITY(1,1) PRIMARY KEY,
        username      NVARCHAR(64)  NOT NULL UNIQUE,
        email         NVARCHAR(150) NOT NULL UNIQUE,
        full_name     NVARCHAR(150) NOT NULL,
        password_hash NVARCHAR(255) NOT NULL,
        role          NVARCHAR(20)  NOT NULL CONSTRAINT DF_users_role DEFAULT N'user',
        is_active     BIT           NOT NULL CONSTRAINT DF_users_active DEFAULT 1,
        created_at    DATETIME2     NOT NULL CONSTRAINT DF_users_created DEFAULT SYSUTCDATETIME(),
        updated_at    DATETIME2     NOT NULL CONSTRAINT DF_users_updated DEFAULT SYSUTCDATETIME(),
        CONSTRAINT CK_users_role CHECK (role IN (N'admin', N'user'))
    );
END
GO

IF OBJECT_ID(N'dbo.categories', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.categories (
        id        INT IDENTITY(1,1) PRIMARY KEY,
        code      NVARCHAR(40)  NOT NULL UNIQUE,
        name      NVARCHAR(100) NOT NULL,
        color_hex NVARCHAR(16)  NOT NULL CONSTRAINT DF_cat_color DEFAULT N'#2563eb',
        is_system BIT           NOT NULL CONSTRAINT DF_cat_sys DEFAULT 1
    );
END
GO

IF OBJECT_ID(N'dbo.expenses', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.expenses (
        id                    INT IDENTITY(1,1) PRIMARY KEY,
        user_id               INT           NOT NULL,
        category_id           INT           NULL,
        seller_name           NVARCHAR(255) NULL,
        seller_address        NVARCHAR(500) NULL,
        seller_phone          NVARCHAR(40)  NULL,
        tax_id                NVARCHAR(40)  NULL,
        invoice_number        NVARCHAR(80)  NULL,
        expense_date          DATE          NOT NULL,
        receipt_timestamp_raw NVARCHAR(80)  NULL,
        subtotal              BIGINT        NULL,
        discount              BIGINT        NOT NULL CONSTRAINT DF_exp_disc DEFAULT 0,
        vat_amount            BIGINT        NOT NULL CONSTRAINT DF_exp_vat DEFAULT 0,
        total_cost            BIGINT        NOT NULL,
        cash_received         BIGINT        NULL,
        change_returned       BIGINT        NULL,
        image_hash            NVARCHAR(64)  NULL,
        payment_method        NVARCHAR(80)  NULL,
        receipt_type          NVARCHAR(80)  NULL,
        business_domain       NVARCHAR(80)  NULL,
        note                  NVARCHAR(500) NULL,
        ocr_engine_used       NVARCHAR(80)  NULL,
        pipeline_mode         NVARCHAR(40)  NOT NULL CONSTRAINT DF_exp_mode DEFAULT N'baseline',
        is_valid              BIT           NOT NULL CONSTRAINT DF_exp_valid DEFAULT 1,
        needs_human_review    BIT           NOT NULL CONSTRAINT DF_exp_hitl DEFAULT 0,
        hitl_status           NVARCHAR(30)  NOT NULL CONSTRAINT DF_exp_hstat DEFAULT N'approved',
        reviewed_by           INT           NULL,
        reviewed_at           DATETIME2     NULL,
        raw_ocr_text          NVARCHAR(MAX) NULL,
        agentic_trace_json    NVARCHAR(MAX) NULL,
        created_at            DATETIME2     NOT NULL CONSTRAINT DF_exp_created DEFAULT SYSUTCDATETIME(),
        updated_at            DATETIME2     NOT NULL CONSTRAINT DF_exp_updated DEFAULT SYSUTCDATETIME(),
        CONSTRAINT FK_expenses_user FOREIGN KEY (user_id) REFERENCES dbo.users(id) ON DELETE CASCADE,
        CONSTRAINT FK_expenses_category FOREIGN KEY (category_id) REFERENCES dbo.categories(id) ON DELETE SET NULL,
        CONSTRAINT FK_expenses_reviewer FOREIGN KEY (reviewed_by) REFERENCES dbo.users(id)
    );
    CREATE INDEX IX_expenses_user_date ON dbo.expenses(user_id, expense_date);
    CREATE INDEX IX_expenses_hitl_status ON dbo.expenses(hitl_status, needs_human_review);
    CREATE INDEX IX_expenses_user_image_hash ON dbo.expenses(user_id, image_hash);
END
GO

IF OBJECT_ID(N'dbo.expense_items', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.expense_items (
        id             INT IDENTITY(1,1) PRIMARY KEY,
        expense_id     INT           NOT NULL,
        item_name      NVARCHAR(255) NOT NULL,
        quantity       FLOAT         NOT NULL CONSTRAINT DF_item_qty DEFAULT 1.0,
        original_price BIGINT        NULL,
        unit_price     BIGINT        NULL,
        total_price    BIGINT        NULL,
        CONSTRAINT FK_items_expense FOREIGN KEY (expense_id) REFERENCES dbo.expenses(id) ON DELETE CASCADE
    );
    CREATE INDEX IX_items_expense_id ON dbo.expense_items(expense_id);
END
GO

IF OBJECT_ID(N'dbo.budgets', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.budgets (
        id                  INT IDENTITY(1,1) PRIMARY KEY,
        user_id             INT          NOT NULL,
        category_id         INT          NULL,
        month_key           NVARCHAR(7)  NOT NULL,
        limit_amount        BIGINT       NOT NULL,
        alert_threshold_pct INT          NOT NULL CONSTRAINT DF_bud_thr DEFAULT 80,
        created_at          DATETIME2    NOT NULL CONSTRAINT DF_bud_created DEFAULT SYSUTCDATETIME(),
        updated_at          DATETIME2    NOT NULL CONSTRAINT DF_bud_updated DEFAULT SYSUTCDATETIME(),
        CONSTRAINT FK_budgets_user FOREIGN KEY (user_id) REFERENCES dbo.users(id) ON DELETE CASCADE,
        CONSTRAINT FK_budgets_category FOREIGN KEY (category_id) REFERENCES dbo.categories(id) ON DELETE SET NULL,
        CONSTRAINT UQ_budgets_user_cat_month UNIQUE (user_id, category_id, month_key)
    );
END
GO

IF OBJECT_ID(N'dbo.audit_logs', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.audit_logs (
        id            INT IDENTITY(1,1) PRIMARY KEY,
        actor_user_id INT           NULL,
        action        NVARCHAR(80)  NOT NULL,
        target_type   NVARCHAR(60)  NULL,
        target_id     NVARCHAR(60)  NULL,
        detail_json   NVARCHAR(MAX) NULL,
        created_at    DATETIME2     NOT NULL CONSTRAINT DF_audit_created DEFAULT SYSUTCDATETIME(),
        CONSTRAINT FK_audit_actor FOREIGN KEY (actor_user_id) REFERENCES dbo.users(id)
    );
END
GO
