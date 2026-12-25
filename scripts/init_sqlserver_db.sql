-- Khoi tao CSDL
IF DB_ID(N'VietReceiptExpenseDB') IS NULL
BEGIN
    CREATE DATABASE [VietReceiptExpenseDB];
END
GO

USE [VietReceiptExpenseDB];
GO

-- Bang users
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

-- Bang categories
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

-- Bang expenses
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
END
GO

-- Bang expense_items
IF OBJECT_ID(N'dbo.expense_items', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.expense_items (
        id             INT IDENTITY(1,1) PRIMARY KEY,
        expense_id     INT            NOT NULL,
        item_name      NVARCHAR(255)  NOT NULL,
        quantity       DECIMAL(10, 3) NOT NULL CONSTRAINT DF_item_qty DEFAULT 1.000,
        original_price BIGINT         NULL,
        unit_price     BIGINT         NULL,
        total_price    BIGINT         NULL,
        CONSTRAINT FK_items_expense FOREIGN KEY (expense_id) REFERENCES dbo.expenses(id) ON DELETE CASCADE
    );
    CREATE INDEX IX_items_expense_id ON dbo.expense_items(expense_id);
END
GO

-- Bang budgets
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

-- Bang audit_logs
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

-- Chi muc truy van
IF NOT EXISTS (
    SELECT 1 FROM sys.indexes
    WHERE name = N'IX_expenses_user_image_hash'
      AND object_id = OBJECT_ID(N'dbo.expenses')
)
BEGIN
    CREATE INDEX IX_expenses_user_image_hash ON dbo.expenses(user_id, image_hash);
END

IF NOT EXISTS (
    SELECT 1 FROM sys.indexes
    WHERE name = N'IX_expenses_user_cat_date'
      AND object_id = OBJECT_ID(N'dbo.expenses')
)
BEGIN
    CREATE INDEX IX_expenses_user_cat_date ON dbo.expenses(user_id, category_id, expense_date);
END

IF NOT EXISTS (
    SELECT 1 FROM sys.indexes
    WHERE name = N'IX_audit_logs_created_at'
      AND object_id = OBJECT_ID(N'dbo.audit_logs')
)
BEGIN
    CREATE INDEX IX_audit_logs_created_at ON dbo.audit_logs(created_at DESC) INCLUDE (actor_user_id, action);
END
GO

-- Rang buoc kiem tra du lieu
IF NOT EXISTS (
    SELECT 1 FROM sys.check_constraints
    WHERE name = N'CK_expenses_amounts'
      AND parent_object_id = OBJECT_ID(N'dbo.expenses')
)
BEGIN
    ALTER TABLE dbo.expenses ADD CONSTRAINT CK_expenses_amounts CHECK (
        total_cost >= 0
        AND discount >= 0
        AND vat_amount >= 0
        AND (subtotal IS NULL OR subtotal >= 0)
        AND (cash_received IS NULL OR cash_received >= 0)
        AND (change_returned IS NULL OR change_returned >= 0)
    );
END

IF NOT EXISTS (
    SELECT 1 FROM sys.check_constraints
    WHERE name = N'CK_expenses_hitl_status'
      AND parent_object_id = OBJECT_ID(N'dbo.expenses')
)
BEGIN
    ALTER TABLE dbo.expenses ADD CONSTRAINT CK_expenses_hitl_status CHECK (
        hitl_status IN (N'approved', N'pending_review', N'rejected')
    );
END

IF NOT EXISTS (
    SELECT 1 FROM sys.check_constraints
    WHERE name = N'CK_expense_items_values'
      AND parent_object_id = OBJECT_ID(N'dbo.expense_items')
)
BEGIN
    ALTER TABLE dbo.expense_items ADD CONSTRAINT CK_expense_items_values CHECK (
        quantity > 0
        AND (original_price IS NULL OR original_price >= 0)
        AND (unit_price IS NULL OR unit_price >= 0)
        AND (total_price IS NULL OR total_price >= 0)
    );
END

IF NOT EXISTS (
    SELECT 1 FROM sys.check_constraints
    WHERE name = N'CK_budgets_values'
      AND parent_object_id = OBJECT_ID(N'dbo.budgets')
)
BEGIN
    ALTER TABLE dbo.budgets ADD CONSTRAINT CK_budgets_values CHECK (
        limit_amount > 0
        AND alert_threshold_pct BETWEEN 1 AND 100
        AND month_key LIKE N'[0-9][0-9][0-9][0-9]-[0-1][0-9]'
        AND RIGHT(month_key, 2) BETWEEN N'01' AND N'12'
    );
END
GO
