-- Chon CSDL
USE [VietReceiptExpenseDB];
GO

-- Bo sung cot con thieu
IF COL_LENGTH(N'dbo.expenses', N'cash_received') IS NULL
    ALTER TABLE dbo.expenses ADD cash_received BIGINT NULL;
IF COL_LENGTH(N'dbo.expenses', N'change_returned') IS NULL
    ALTER TABLE dbo.expenses ADD change_returned BIGINT NULL;
IF COL_LENGTH(N'dbo.expenses', N'image_hash') IS NULL
    ALTER TABLE dbo.expenses ADD image_hash NVARCHAR(64) NULL;
IF COL_LENGTH(N'dbo.expense_items', N'original_price') IS NULL
    ALTER TABLE dbo.expense_items ADD original_price BIGINT NULL;
GO

-- Chuyen kieu quantity sang DECIMAL(10, 3)
IF EXISTS (
    SELECT 1
    FROM sys.columns c
    JOIN sys.types t ON c.user_type_id = t.user_type_id
    WHERE c.object_id = OBJECT_ID(N'dbo.expense_items')
      AND c.name = N'quantity'
      AND t.name = N'float'
)
BEGIN
    DECLARE @df_qty SYSNAME;
    SELECT @df_qty = dc.name
    FROM sys.default_constraints dc
    JOIN sys.columns c
      ON dc.parent_object_id = c.object_id
     AND dc.parent_column_id = c.column_id
    WHERE dc.parent_object_id = OBJECT_ID(N'dbo.expense_items')
      AND c.name = N'quantity';

    IF @df_qty IS NOT NULL
    BEGIN
        DECLARE @drop_sql NVARCHAR(300) =
            N'ALTER TABLE dbo.expense_items DROP CONSTRAINT ' + QUOTENAME(@df_qty) + N';';
        EXEC sp_executesql @drop_sql;
    END

    ALTER TABLE dbo.expense_items ALTER COLUMN quantity DECIMAL(10, 3) NOT NULL;
    ALTER TABLE dbo.expense_items ADD CONSTRAINT DF_item_qty DEFAULT 1.000 FOR quantity;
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
