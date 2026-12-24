-- ============================================================================
-- MIGRATION V2 (IDEMPOTENT) - MICROSOFT SQL SERVER (VietReceiptExpenseDB)
-- Bổ sung cột tài chính & chống lưu trùng hóa đơn:
--   - dbo.expenses: cash_received, change_returned, image_hash + IX_expenses_user_image_hash
--   - dbo.expense_items: original_price
-- ============================================================================

USE [VietReceiptExpenseDB];
GO

IF COL_LENGTH(N'dbo.expenses', N'cash_received') IS NULL
BEGIN
    ALTER TABLE dbo.expenses ADD cash_received BIGINT NULL;
END
GO

IF COL_LENGTH(N'dbo.expenses', N'change_returned') IS NULL
BEGIN
    ALTER TABLE dbo.expenses ADD change_returned BIGINT NULL;
END
GO

IF COL_LENGTH(N'dbo.expenses', N'image_hash') IS NULL
BEGIN
    ALTER TABLE dbo.expenses ADD image_hash NVARCHAR(64) NULL;
END
GO

IF NOT EXISTS (
    SELECT 1
    FROM sys.indexes
    WHERE name = N'IX_expenses_user_image_hash'
      AND object_id = OBJECT_ID(N'dbo.expenses')
)
BEGIN
    CREATE INDEX IX_expenses_user_image_hash ON dbo.expenses(user_id, image_hash);
END
GO

IF COL_LENGTH(N'dbo.expense_items', N'original_price') IS NULL
BEGIN
    ALTER TABLE dbo.expense_items ADD original_price BIGINT NULL;
END
GO
