/**
 * Phân hệ Quản lý Chi tiêu, Ngân sách (User) và Quản trị Hệ thống / Duyệt HITL (Admin)
 * Kết nối trực tiếp tới Backend FastAPI lưu trữ trên Microsoft SQL Server.
 */
(function () {
    const TOKEN_KEY = "vietreceipt_jwt_token_v1";
    const USER_KEY = "vietreceipt_auth_user_v1";
    let authUser = null;
    let expenseCatChart = null;
    let categoriesCache = [];

    function getToken() {
        return localStorage.getItem(TOKEN_KEY) || "";
    }

    function setSession(token, user) {
        if (token && user) {
            localStorage.setItem(TOKEN_KEY, token);
            localStorage.setItem(USER_KEY, JSON.stringify(user));
            authUser = user;
        } else {
            localStorage.removeItem(TOKEN_KEY);
            localStorage.removeItem(USER_KEY);
            authUser = null;
        }
        renderAuthHeader();
    }

    function fmtVnd(n) {
        return new Intl.NumberFormat("vi-VN").format(Number(n || 0)) + " ₫";
    }

    function escapeHtml(val) {
        return String(val ?? "")
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#39;");
    }

    function toast(msg, type = "info") {
        if (typeof window.showToast === "function") {
            window.showToast(msg, type);
        } else {
            console.log(`[${type}] ${msg}`);
        }
    }

    function showConfirmDialog({ title = "Xác nhận thao tác", message = "", confirmText = "Xác nhận", tone = "danger" } = {}) {
        return new Promise((resolve) => {
            const modal = document.getElementById("confirm-dialog");
            const titleEl = document.getElementById("confirm-dialog-title");
            const msgEl = document.getElementById("confirm-dialog-msg");
            const okBtn = document.getElementById("confirm-dialog-ok");
            const cancelBtn = document.getElementById("confirm-dialog-cancel");
            const iconBox = document.getElementById("confirm-dialog-icon");
            if (!modal || !okBtn || !cancelBtn) {
                resolve(false);
                return;
            }
            if (titleEl) titleEl.textContent = title;
            if (msgEl) msgEl.textContent = message;
            okBtn.textContent = confirmText;
            if (tone === "danger") {
                okBtn.className = "h-9 px-4 rounded-lg bg-rose-600 hover:bg-rose-700 text-xs font-semibold text-white shadow-sm transition";
                if (iconBox) iconBox.className = "w-10 h-10 rounded-xl bg-rose-50 border border-rose-200/80 text-rose-600 flex items-center justify-center shrink-0";
            } else {
                okBtn.className = "h-9 px-4 rounded-lg bg-primary-600 hover:bg-primary-700 text-xs font-semibold text-white shadow-sm transition";
                if (iconBox) iconBox.className = "w-10 h-10 rounded-xl bg-blue-50 border border-blue-200/80 text-primary-600 flex items-center justify-center shrink-0";
            }

            modal.classList.remove("hidden");
            const cleanup = (result) => {
                modal.classList.add("hidden");
                okBtn.removeEventListener("click", onOk);
                cancelBtn.removeEventListener("click", onCancel);
                modal.removeEventListener("click", onBackdrop);
                document.removeEventListener("keydown", onEsc);
                resolve(result);
            };
            const onOk = () => cleanup(true);
            const onCancel = () => cleanup(false);
            const onBackdrop = (e) => { if (e.target === modal) cleanup(false); };
            const onEsc = (e) => { if (e.key === "Escape") cleanup(false); };

            okBtn.addEventListener("click", onOk);
            cancelBtn.addEventListener("click", onCancel);
            modal.addEventListener("click", onBackdrop);
            document.addEventListener("keydown", onEsc);
        });
    }

    async function apiFetch(url, options = {}) {
        const headers = Object.assign({ "Content-Type": "application/json" }, options.headers || {});
        const tk = getToken();
        if (tk) headers["Authorization"] = "Bearer " + tk;
        const resp = await fetch(url, Object.assign({}, options, { headers }));
        const data = await resp.json().catch(() => ({}));
        if (!resp.ok) {
            throw new Error(data.detail || `Lỗi HTTP ${resp.status}`);
        }
        return data;
    }

    function renderAuthHeader() {
        const loginBtn = document.getElementById("btn-open-auth");
        const userChip = document.getElementById("auth-user-chip");
        const userNameEl = document.getElementById("auth-user-name");
        const userRoleEl = document.getElementById("auth-user-role");
        const userAvatarEl = document.getElementById("auth-user-avatar");
        const adminTabBtn = document.getElementById("tab-btn-admin");

        if (authUser) {
            loginBtn?.classList.add("hidden");
            userChip?.classList.remove("hidden");
            const displayName = authUser.full_name || authUser.username || "User";
            if (userNameEl) userNameEl.textContent = displayName;
            if (userAvatarEl) {
                const isAdm = (authUser.role || "").toLowerCase() === "admin";
                userAvatarEl.textContent = displayName.trim().charAt(0).toUpperCase() || "U";
                userAvatarEl.className = isAdm
                    ? "w-6 h-6 rounded-md bg-rose-600 text-white text-[11px] font-bold flex items-center justify-center shrink-0"
                    : "w-6 h-6 rounded-md bg-primary-600 text-white text-[11px] font-bold flex items-center justify-center shrink-0";
            }
            if (userRoleEl) {
                const isAdm = (authUser.role || "").toLowerCase() === "admin";
                userRoleEl.textContent = isAdm ? "ADMIN" : "USER";
                userRoleEl.className = isAdm
                    ? "px-1.5 py-0.5 rounded text-[9px] font-bold tracking-wide bg-rose-100 text-rose-700 shrink-0"
                    : "px-1.5 py-0.5 rounded text-[9px] font-bold tracking-wide bg-blue-100 text-blue-700 shrink-0";
                if (adminTabBtn) {
                    adminTabBtn.classList.toggle("hidden", !isAdm);
                }
            }
        } else {
            loginBtn?.classList.remove("hidden");
            userChip?.classList.add("hidden");
            adminTabBtn?.classList.add("hidden");
        }
    }

    function activateTab(tabName) {
        if (tabName === "expenses" && !authUser) {
            openAuthModal("login");
            return;
        }
        if (tabName === "admin" && (!authUser || authUser.role !== "admin")) {
            toast("Chức năng chỉ dành cho Quản trị viên (Admin).", "error");
            return;
        }

        const views = {
            studio: document.getElementById("view-studio"),
            benchmarks: document.getElementById("view-benchmarks"),
            expenses: document.getElementById("view-expenses"),
            admin: document.getElementById("view-admin"),
        };
        const btns = {
            studio: document.getElementById("tab-btn-studio"),
            benchmarks: document.getElementById("tab-btn-benchmarks"),
            expenses: document.getElementById("tab-btn-expenses"),
            admin: document.getElementById("tab-btn-admin"),
        };

        Object.entries(views).forEach(([k, el]) => {
            if (!el) return;
            el.classList.toggle("hidden", k !== tabName);
        });
        Object.entries(btns).forEach(([k, btn]) => {
            if (!btn) return;
            btn.classList.toggle("tab-active", k === tabName);
            btn.classList.toggle("tab-inactive", k !== tabName);
        });

        if (tabName === "expenses") {
            loadExpenseDashboard();
        } else if (tabName === "admin") {
            loadAdminDashboard();
        }
    }

    function showAuthInlineAlert(msg, type = "error") {
        const el = document.getElementById("auth-inline-alert");
        if (!el) return;
        if (!msg) {
            el.classList.add("hidden");
            el.textContent = "";
            return;
        }
        el.classList.remove("hidden");
        el.textContent = msg;
        el.className =
            type === "success"
                ? "rounded-lg px-3.5 py-2.5 text-xs font-medium border bg-emerald-50 text-emerald-800 border-emerald-200"
                : "rounded-lg px-3.5 py-2.5 text-xs font-medium border bg-rose-50 text-rose-700 border-rose-200";
    }

    function openAuthModal(mode = "login") {
        const modal = document.getElementById("auth-modal");
        if (!modal) return;
        showAuthInlineAlert("");
        modal.classList.remove("hidden");
        toggleAuthMode(mode);
        setTimeout(() => document.getElementById("auth-ident")?.focus(), 60);
    }

    function closeAuthModal() {
        document.getElementById("auth-modal")?.classList.add("hidden");
        showAuthInlineAlert("");
    }

    function toggleAuthMode(mode) {
        const isReg = mode === "register";
        showAuthInlineAlert("");
        document.getElementById("auth-register-top")?.classList.toggle("hidden", !isReg);
        document.getElementById("auth-email-wrap")?.classList.toggle("hidden", !isReg);
        document.getElementById("auth-confirm-wrap")?.classList.toggle("hidden", !isReg);
        document.getElementById("auth-pw-strength-wrap")?.classList.toggle("hidden", !isReg);
        document.getElementById("auth-login-ident-wrap")?.classList.toggle("hidden", isReg);

        const pwGrid = document.getElementById("auth-pw-grid");
        if (pwGrid) {
            pwGrid.className = "grid grid-cols-1 gap-3.5";
        }
        document.getElementById("auth-modal-title").textContent = isReg ? "Tạo tài khoản" : "Chào mừng trở lại";
        const sub = document.getElementById("auth-modal-subtitle");
        if (sub) {
            sub.textContent = isReg
                ? "Bắt đầu quản lý hóa đơn và chi tiêu của bạn."
                : "Đăng nhập để lưu hóa đơn và theo dõi chi tiêu của bạn.";
        }
        const submitTxt = document.getElementById("auth-submit-text");
        if (submitTxt) submitTxt.textContent = isReg ? "Tạo tài khoản" : "Đăng nhập";
        const promptEl = document.getElementById("auth-footer-prompt");
        const linkEl = document.getElementById("auth-toggle-mode-link");
        if (promptEl) promptEl.textContent = isReg ? "Đã có tài khoản?" : "Chưa có tài khoản?";
        if (linkEl) linkEl.textContent = isReg ? "Đăng nhập" : "Tạo tài khoản";

        document.getElementById("auth-form").dataset.mode = mode;
    }

    async function handleAuthSubmit(ev) {
        ev.preventDefault();
        showAuthInlineAlert("");
        const mode = ev.target.dataset.mode || "login";
        const password = document.getElementById("auth-password").value;
        const submitBtn = document.getElementById("auth-submit-btn");
        const spinner = document.getElementById("auth-submit-spinner");

        if (mode === "register") {
            const confirmPw = document.getElementById("auth-password-confirm")?.value || "";
            if (password.length < 6) {
                showAuthInlineAlert("Mật khẩu cần tối thiểu 6 ký tự.");
                return;
            }
            if (password !== confirmPw) {
                showAuthInlineAlert("Mật khẩu xác nhận không khớp.");
                return;
            }
        }

        if (submitBtn) submitBtn.disabled = true;
        spinner?.classList.remove("hidden");
        try {
            let res;
            if (mode === "register") {
                const username = document.getElementById("auth-reg-username").value.trim();
                const email = document.getElementById("auth-email").value.trim();
                const fullName = document.getElementById("auth-fullname").value.trim();
                if (!username || !fullName || !email) {
                    showAuthInlineAlert("Vui lòng điền đầy đủ Họ tên, Tên đăng nhập và Email.");
                    return;
                }
                res = await apiFetch("/api/auth/register", {
                    method: "POST",
                    body: JSON.stringify({ username, email, full_name: fullName, password }),
                });
                toast("Tạo tài khoản thành công!", "success");
            } else {
                const ident = document.getElementById("auth-ident").value.trim();
                if (!ident) {
                    showAuthInlineAlert("Vui lòng nhập tên đăng nhập hoặc email.");
                    return;
                }
                res = await apiFetch("/api/auth/login", {
                    method: "POST",
                    body: JSON.stringify({ username_or_email: ident, password }),
                });
                toast(`Xin chào ${res.user.full_name}!`, "success");
            }
            setSession(res.access_token, res.user);
            closeAuthModal();
            await loadCategories();
        } catch (err) {
            showAuthInlineAlert(err.message);
        } finally {
            if (submitBtn) submitBtn.disabled = false;
            spinner?.classList.add("hidden");
        }
    }

    async function loadCategories() {
        try {
            categoriesCache = await apiFetch("/api/categories");
            const filterSel = document.getElementById("exp-filter-category");
            const budgetSel = document.getElementById("budget-category-code");
            if (filterSel) {
                filterSel.innerHTML = '<option value="">Tất cả danh mục</option>';
                categoriesCache.forEach((c) => {
                    const o = document.createElement("option");
                    o.value = c.code;
                    o.textContent = c.name;
                    filterSel.appendChild(o);
                });
            }
            if (budgetSel) {
                budgetSel.innerHTML = '<option value="ALL">Tổng ngân sách toàn tháng</option>';
                categoriesCache.forEach((c) => {
                    const o = document.createElement("option");
                    o.value = c.code;
                    o.textContent = c.name;
                    budgetSel.appendChild(o);
                });
            }
        } catch (err) {
            console.warn("Chưa tải được danh mục SQL Server:", err.message);
        }
    }

    async function saveCurrentReceiptToExpenses(allowDuplicate = false) {
        if (!authUser) {
            toast("Vui lòng đăng nhập để lưu hóa đơn vào Sổ chi tiêu SQL Server.", "info");
            openAuthModal("login");
            return;
        }
        const rd = typeof window.collectEditedData === "function"
            ? window.collectEditedData()
            : window.currentExtractedData;
        if (!rd || (!rd.total_cost && rd.total_cost !== 0)) {
            toast("Chưa có dữ liệu hóa đơn đã quét để lưu.", "info");
            return;
        }
        const saveBtn = document.getElementById("btn-save-expense");
        if (saveBtn) saveBtn.disabled = true;

        const cls = window.currentClassification || {};
        const payload = {
            seller_name: rd.seller_name || "Hóa đơn bán lẻ",
            seller_address: rd.seller_address || null,
            seller_phone: rd.seller_phone || null,
            tax_id: rd.tax_id || null,
            invoice_number: rd.invoice_number || null,
            receipt_timestamp_raw: rd.timestamp || null,
            subtotal: rd.subtotal ?? null,
            discount: rd.discount || 0,
            vat_amount: rd.vat_amount || 0,
            total_cost: Number(rd.total_cost || 0),
            cash_received: rd.cash_received != null ? Number(rd.cash_received) : null,
            change_returned: rd.change_returned != null ? Number(rd.change_returned) : null,
            image_hash: window.currentImageHash || null,
            allow_duplicate: Boolean(allowDuplicate),
            payment_method: rd.payment_method || null,
            receipt_type: cls.document_type || null,
            business_domain: cls.business_domain || null,
            ocr_engine_used: window.currentOcrEngineUsed || null,
            pipeline_mode: document.getElementById("select-pipeline-mode")?.value || "baseline",
            is_valid: window.lastExtractionValid !== false,
            needs_human_review: Boolean(window.lastNeedsHumanReview),
            raw_ocr_text: window.currentRawOcrText || "",
            agentic_trace: window.currentAgenticTrace || null,
            items: (rd.items || []).map((it) => ({
                item_name: it.item_name || "Mặt hàng",
                quantity: Number(it.quantity || 1),
                original_price: it.original_price != null ? Number(it.original_price) : null,
                unit_price: it.unit_price != null ? Number(it.unit_price) : null,
                total_price: it.total_price != null ? Number(it.total_price) : null,
            })),
        };
        try {
            const headers = { "Content-Type": "application/json" };
            const tk = getToken();
            if (tk) headers["Authorization"] = "Bearer " + tk;
            const resp = await fetch("/api/expenses", {
                method: "POST",
                headers,
                body: JSON.stringify(payload),
            });
            const res = await resp.json().catch(() => ({}));
            if (resp.status === 409) {
                const force = await showConfirmDialog({
                    title: "Hóa đơn đã được lưu trước đó",
                    message: `${res.detail || "Hóa đơn này đã tồn tại trong Sổ chi tiêu."} Bạn có chắc muốn lưu thêm bản sao mới không?`,
                    confirmText: "Vẫn lưu bản sao",
                    tone: "primary",
                });
                if (force) {
                    if (saveBtn) saveBtn.disabled = false;
                    return saveCurrentReceiptToExpenses(true);
                }
                return;
            }
            if (!resp.ok) {
                throw new Error(res.detail || `Lỗi HTTP ${resp.status}`);
            }
            toast(`Đã lưu hóa đơn #${res.expense.id} (${fmtVnd(res.expense.total_cost)}) vào SQL Server!`, "success");
            if (res.budget_alerts && res.budget_alerts.length > 0) {
                const top = res.budget_alerts[0];
                toast(
                    `CẢNH BÁO NGÂN SÁCH (${top.category_name}): Đã dùng ${top.usage_pct}% (${fmtVnd(top.spent_amount)} / ${fmtVnd(top.limit_amount)})!`,
                    "error"
                );
            }
        } catch (err) {
            toast("Lưu sổ chi tiêu thất bại: " + err.message, "error");
        } finally {
            if (saveBtn) saveBtn.disabled = false;
        }
    }

    async function loadExpenseDashboard() {
        const monthInput = document.getElementById("exp-filter-month");
        const month = monthInput ? monthInput.value : "";
        const cat = document.getElementById("exp-filter-category")?.value || "";
        const search = document.getElementById("exp-filter-search")?.value.trim() || "";

        try {
            const q = new URLSearchParams();
            if (month) q.set("month", month);
            if (cat) q.set("category_code", cat);
            if (search) q.set("search", search);

            const summaryUrl = month
                ? `/api/expenses/summary?month=${encodeURIComponent(month)}`
                : `/api/expenses/summary?all_time=true`;
            const [summary, listRes] = await Promise.all([
                apiFetch(summaryUrl),
                apiFetch(`/api/expenses?${q.toString()}`),
            ]);

            document.getElementById("exp-kpi-total").textContent = fmtVnd(summary.total_spent);
            document.getElementById("exp-kpi-count").textContent = String(summary.receipt_count);
            document.getElementById("exp-kpi-hitl").textContent = String(summary.pending_hitl_count);

            renderExpenseChart(summary.by_category || []);
            renderBudgetProgress(summary.budgets || []);
            renderExpenseTable(listRes.expenses || []);
        } catch (err) {
            toast("Không tải được dữ liệu Sổ chi tiêu: " + err.message, "error");
        }
    }

    function renderExpenseChart(byCat) {
        const canvas = document.getElementById("chart-expense-category");
        if (!canvas || typeof Chart === "undefined") return;
        if (expenseCatChart) expenseCatChart.destroy();
        const isDark = document.body.classList.contains("dark-mode");
        expenseCatChart = new Chart(canvas.getContext("2d"), {
            type: "doughnut",
            data: {
                labels: byCat.length ? byCat.map((x) => x.category_name) : ["Chưa có chi tiêu"],
                datasets: [
                    {
                        data: byCat.length ? byCat.map((x) => x.amount) : [1],
                        backgroundColor: byCat.length ? byCat.map((x) => x.color_hex) : [isDark ? "#334155" : "#e2e8f0"],
                        borderWidth: 0,
                        hoverOffset: 4,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                cutout: "72%",
                plugins: {
                    legend: {
                        position: "bottom",
                        labels: {
                            boxWidth: 10,
                            boxHeight: 10,
                            usePointStyle: true,
                            pointStyle: "circle",
                            padding: 14,
                            color: isDark ? "#94a3b8" : "#475569",
                            font: { size: 11 },
                        },
                    },
                },
            },
        });
    }

    function renderBudgetProgress(budgets) {
        const box = document.getElementById("exp-budgets-list");
        if (!box) return;
        if (!budgets.length) {
            box.innerHTML = '<div class="text-xs text-slate-500">Chưa đặt hạn mức ngân sách cho tháng này.</div>';
            return;
        }
        box.innerHTML = budgets
            .map((b) => {
                const barW = Math.min(100, b.usage_pct);
                const barCol =
                    b.status === "exceeded" ? "bg-rose-600" : b.status === "warning" ? "bg-amber-500" : "bg-emerald-600";
                const badge =
                    b.status === "exceeded"
                        ? '<span class="px-1.5 py-0.5 rounded bg-rose-100 text-rose-700 text-[10px] font-bold">VƯỢT HẠN MỨC</span>'
                        : b.status === "warning"
                        ? '<span class="px-1.5 py-0.5 rounded bg-amber-100 text-amber-700 text-[10px] font-bold">SẮP CHẠM NGƯỠNG</span>'
                        : '<span class="px-1.5 py-0.5 rounded bg-emerald-100 text-emerald-700 text-[10px] font-bold">AN TOÀN</span>';
                return `
                <div class="p-3 rounded-lg border border-slate-200 bg-slate-50 space-y-1.5">
                    <div class="flex items-center justify-between text-xs">
                        <span class="font-semibold text-slate-800">${escapeHtml(b.category_name)}</span>
                        ${badge}
                    </div>
                    <div class="w-full h-2 rounded-full bg-slate-200 overflow-hidden">
                        <div class="${barCol} h-full" style="width:${barW}%"></div>
                    </div>
                    <div class="flex items-center justify-between text-[11px] text-slate-600 num-clean">
                        <span>Đã chi: <strong>${fmtVnd(b.spent_amount)}</strong> (${b.usage_pct}%)</span>
                        <span>Hạn mức: <strong>${fmtVnd(b.limit_amount)}</strong></span>
                    </div>
                </div>`;
            })
            .join("");
    }

    function renderExpenseTable(rows) {
        const tbody = document.getElementById("exp-table-body");
        if (!tbody) return;
        if (!rows.length) {
            tbody.innerHTML = '<tr><td colspan="6" class="py-10 text-center text-slate-400 text-xs">Chưa có giao dịch nào trong bộ lọc này.</td></tr>';
            return;
        }
        tbody.innerHTML = rows
            .map((r) => {
                const stBadge =
                    r.hitl_status === "pending_review"
                        ? '<span class="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full bg-amber-50 text-amber-700 border border-amber-200/70 text-[11px] font-medium whitespace-nowrap"><span class="w-1.5 h-1.5 rounded-full bg-amber-500"></span>Chờ duyệt</span>'
                        : r.hitl_status === "rejected"
                        ? '<span class="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full bg-rose-50 text-rose-700 border border-rose-200/70 text-[11px] font-medium whitespace-nowrap"><span class="w-1.5 h-1.5 rounded-full bg-rose-500"></span>Từ chối</span>'
                        : '<span class="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full bg-emerald-50 text-emerald-700 border border-emerald-200/70 text-[11px] font-medium whitespace-nowrap"><span class="w-1.5 h-1.5 rounded-full bg-emerald-500"></span>Đã duyệt</span>';
                const itemCount = (r.items || []).length;
                return `
                <tr class="hover:bg-slate-50 transition-colors">
                    <td class="py-3 px-4 font-mono text-[11px] text-slate-500 whitespace-nowrap">${escapeHtml(r.expense_date || "")}</td>
                    <td class="py-3 px-4">
                        <div class="font-medium text-slate-900 leading-snug">${escapeHtml(r.seller_name || "Không rõ")}</div>
                        <div class="text-[11px] text-slate-400 mt-0.5">${itemCount} mặt hàng</div>
                    </td>
                    <td class="py-3 px-4 whitespace-nowrap">
                        <span class="inline-flex items-center gap-1.5 text-[11px] text-slate-600">
                            <span class="w-2 h-2 rounded-full shrink-0" style="background:${escapeHtml(r.category_color || "#64748b")}"></span>
                            <span>${escapeHtml(r.category_name)}</span>
                        </span>
                    </td>
                    <td class="py-3 px-4 text-right font-semibold text-slate-900 num-clean whitespace-nowrap">${fmtVnd(r.total_cost)}</td>
                    <td class="py-3 px-4 whitespace-nowrap">${stBadge}</td>
                    <td class="py-3 px-4 text-right whitespace-nowrap">
                        <button data-del-exp="${escapeHtml(r.id)}" class="exp-del-btn" title="Xóa khoản chi tiêu">Xóa</button>
                    </td>
                </tr>`;
            })
            .join("");

        tbody.querySelectorAll("[data-del-exp]").forEach((btn) => {
            btn.addEventListener("click", async () => {
                const id = btn.getAttribute("data-del-exp");
                const ok = await showConfirmDialog({
                    title: "Xóa khoản chi tiêu",
                    message: `Bạn có chắc chắn muốn xóa khoản chi tiêu #${id}? Dữ liệu sẽ bị xóa vĩnh viễn khỏi Microsoft SQL Server.`,
                    confirmText: "Xóa khoản chi",
                    tone: "danger",
                });
                if (!ok) return;
                try {
                    await apiFetch(`/api/expenses/${id}`, { method: "DELETE" });
                    toast(`Đã xóa khoản chi tiêu #${id}.`, "info");
                    loadExpenseDashboard();
                } catch (err) {
                    toast(err.message, "error");
                }
            });
        });
    }

    async function handleSaveBudget(ev) {
        ev.preventDefault();
        const now = new Date();
        const defaultMonth = `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, "0")}`;
        const monthKey = document.getElementById("exp-filter-month")?.value || defaultMonth;
        const categoryCode = document.getElementById("budget-category-code").value;
        const limitAmount = parseInt(document.getElementById("budget-limit-amount").value, 10);
        const threshold = parseInt(document.getElementById("budget-threshold-pct").value, 10) || 80;
        if (!monthKey || !limitAmount || limitAmount <= 0) {
            toast("Vui lòng nhập tháng và hạn mức hợp lệ.", "error");
            return;
        }
        try {
            await apiFetch("/api/budgets", {
                method: "POST",
                body: JSON.stringify({
                    month_key: monthKey,
                    category_code: categoryCode,
                    limit_amount: limitAmount,
                    alert_threshold_pct: threshold,
                }),
            });
            toast("Đã lưu hạn mức ngân sách vào SQL Server!", "success");
            loadExpenseDashboard();
        } catch (err) {
            toast(err.message, "error");
        }
    }

    async function exportMonthlyExcel() {
        const month = document.getElementById("exp-filter-month")?.value || "";
        const tk = getToken();
        if (!tk) return openAuthModal("login");
        try {
            const resp = await fetch(`/api/expenses/export/excel${month ? "?month=" + encodeURIComponent(month) : ""}`, {
                headers: { Authorization: "Bearer " + tk },
            });
            if (!resp.ok) throw new Error("Xuất Excel thất bại.");
            const blob = await resp.blob();
            const url = URL.createObjectURL(blob);
            const a = document.createElement("a");
            a.href = url;
            a.download = `SoChiTieu_${month || "thang"}.xlsx`;
            a.click();
            URL.revokeObjectURL(url);
        } catch (err) {
            toast(err.message, "error");
        }
    }

    async function loadAdminDashboard() {
        try {
            const [ov, usersRes, hitlRes, logsRes] = await Promise.all([
                apiFetch("/api/admin/overview"),
                apiFetch("/api/admin/users"),
                apiFetch("/api/admin/hitl-queue"),
                apiFetch("/api/admin/audit-logs"),
            ]);

            document.getElementById("adm-kpi-users").textContent = `${ov.active_users} / ${ov.total_users}`;
            document.getElementById("adm-kpi-expenses").textContent = String(ov.total_expenses);
            document.getElementById("adm-kpi-volume").textContent = fmtVnd(ov.total_spending_vnd);
            document.getElementById("adm-kpi-hitl").textContent = String(ov.pending_hitl_count);

            const uBody = document.getElementById("adm-users-body");
            if (uBody) {
                uBody.innerHTML = (usersRes.users || [])
                    .map(
                        (u) => `
                    <tr class="border-b border-slate-100">
                        <td class="py-2 px-3 font-mono text-[11px]">#${escapeHtml(u.id)}</td>
                        <td class="py-2 px-3 font-medium text-slate-800">${escapeHtml(u.full_name)} <span class="text-slate-400">(@${escapeHtml(u.username)})</span></td>
                        <td class="py-2 px-3 text-[11px] text-slate-600">${escapeHtml(u.email)}</td>
                        <td class="py-2 px-3"><span class="px-2 py-0.5 rounded text-[10px] font-bold ${u.role === "admin" ? "bg-rose-100 text-rose-700" : "bg-blue-100 text-blue-700"}">${escapeHtml((u.role || "").toUpperCase())}</span></td>
                        <td class="py-2 px-3 text-right num-clean text-xs">${Number(u.expense_count || 0)} đơn / ${fmtVnd(u.total_spent)}</td>
                        <td class="py-2.5 px-3 text-right space-x-1.5 whitespace-nowrap">
                            <button data-toggle-role="${escapeHtml(u.id)}" data-next-role="${u.role === "admin" ? "user" : "admin"}" class="px-2.5 py-1 rounded-md bg-indigo-50 hover:bg-indigo-100 text-indigo-700 border border-indigo-200/80 text-[11px] font-semibold transition">Đổi quyền</button>
                            <button data-toggle-active="${escapeHtml(u.id)}" data-next-active="${u.is_active ? "0" : "1"}" class="px-2.5 py-1 rounded-md ${u.is_active ? "bg-rose-50 hover:bg-rose-100 text-rose-700 border-rose-200/80" : "bg-emerald-50 hover:bg-emerald-100 text-emerald-700 border-emerald-200/80"} border text-[11px] font-semibold transition">${u.is_active ? "Khóa" : "Mở khóa"}</button>
                        </td>
                    </tr>`
                    )
                    .join("");

                uBody.querySelectorAll("[data-toggle-active]").forEach((btn) => {
                    btn.addEventListener("click", async () => {
                        const id = btn.getAttribute("data-toggle-active");
                        const nextActive = btn.getAttribute("data-next-active") === "1";
                        try {
                            await apiFetch(`/api/admin/users/${id}/status`, {
                                method: "PATCH",
                                body: JSON.stringify({ is_active: nextActive }),
                            });
                            toast("Đã cập nhật trạng thái tài khoản.", "success");
                            loadAdminDashboard();
                        } catch (err) {
                            toast(err.message, "error");
                        }
                    });
                });

                uBody.querySelectorAll("[data-toggle-role]").forEach((btn) => {
                    btn.addEventListener("click", async () => {
                        const id = btn.getAttribute("data-toggle-role");
                        const nextRole = btn.getAttribute("data-next-role");
                        try {
                            await apiFetch(`/api/admin/users/${id}/role`, {
                                method: "PATCH",
                                body: JSON.stringify({ role: nextRole }),
                            });
                            toast(`Đã chuyển quyền sang ${nextRole.toUpperCase()}.`, "success");
                            loadAdminDashboard();
                        } catch (err) {
                            toast(err.message, "error");
                        }
                    });
                });
            }

            const hBody = document.getElementById("adm-hitl-body");
            if (hBody) {
                const items = hitlRes.items || [];
                const hitlMap = new Map(items.map((x) => [String(x.id), x]));
                hBody.innerHTML = items.length
                    ? items
                          .map(
                              (it) => `
                        <tr class="border-b border-slate-100">
                            <td class="py-2 px-3 font-mono text-[11px]">#${escapeHtml(it.id)} (@${escapeHtml(it.owner_username)})</td>
                            <td class="py-2 px-3 font-medium">${escapeHtml(it.seller_name || "Không rõ")}</td>
                            <td class="py-2 px-3 text-right font-bold num-clean">${fmtVnd(it.total_cost)}</td>
                            <td class="py-2 px-3 text-[11px] text-slate-500">${escapeHtml(it.pipeline_mode)} (${escapeHtml(it.ocr_engine_used || "-")})</td>
                            <td class="py-2 px-3 text-right">
                                <button data-hitl-review="${escapeHtml(it.id)}" class="px-2.5 py-1 rounded bg-primary-600 hover:bg-primary-700 text-white text-[11px] font-semibold">Kiểm duyệt</button>
                            </td>
                        </tr>`
                          )
                          .join("")
                    : '<tr><td colspan="5" class="py-5 text-center text-xs text-slate-400">Không có hóa đơn nào đang chờ duyệt HITL.</td></tr>';

                hBody.querySelectorAll("[data-hitl-review]").forEach((btn) => {
                    btn.addEventListener("click", () => {
                        const id = btn.getAttribute("data-hitl-review");
                        const target = hitlMap.get(String(id));
                        if (target) openHitlReviewModal(target);
                    });
                });
            }

            const logEl = document.getElementById("adm-audit-list");
            if (logEl) {
                const logs = logsRes.logs || [];
                logEl.innerHTML = logs.length
                    ? logs
                          .slice(0, 12)
                          .map(
                              (l) =>
                                  `<div class="text-[11px] font-mono p-2 rounded bg-slate-50 border border-slate-200">[${escapeHtml((l.created_at || "").slice(0, 19))}] <strong>${escapeHtml(l.action)}</strong> → ${escapeHtml(l.target_type)}#${escapeHtml(l.target_id)} ${escapeHtml(l.detail_json || "")}</div>`
                          )
                          .join("")
                    : '<div class="text-xs text-slate-400">Chưa có nhật ký kiểm toán.</div>';
            }
        } catch (err) {
            toast("Lỗi tải trang Quản trị: " + err.message, "error");
        }
    }

    let currentHitlItem = null;

    function openHitlReviewModal(item) {
        const modal = document.getElementById("hitl-review-modal");
        if (!modal || !item) return;
        currentHitlItem = item;
        const titleEl = document.getElementById("hitl-modal-title");
        const metaEl = document.getElementById("hitl-modal-meta");
        const sellerEl = document.getElementById("hitl-edit-seller");
        const totalEl = document.getElementById("hitl-edit-total");
        const noteEl = document.getElementById("hitl-edit-note");

        if (titleEl) titleEl.textContent = `Kiểm duyệt hóa đơn #${item.id}`;
        if (metaEl) metaEl.textContent = `Chủ sở hữu: @${item.owner_username || "?"} • Chế độ: ${item.pipeline_mode || "baseline"} (${item.ocr_engine_used || "-"})`;
        if (sellerEl) sellerEl.value = item.seller_name || "";
        if (totalEl) totalEl.value = item.total_cost != null ? String(item.total_cost) : "0";
        if (noteEl) noteEl.value = "";
        modal.classList.remove("hidden");
    }

    function closeHitlReviewModal() {
        document.getElementById("hitl-review-modal")?.classList.add("hidden");
        currentHitlItem = null;
    }

    async function submitHitlReview(decision) {
        if (!currentHitlItem) return;
        const id = currentHitlItem.id;
        const sellerVal = document.getElementById("hitl-edit-seller")?.value.trim();
        const totalRaw = document.getElementById("hitl-edit-total")?.value;
        const noteVal = document.getElementById("hitl-edit-note")?.value.trim();
        const totalParsed = totalRaw !== "" && totalRaw != null ? parseInt(totalRaw, 10) : null;
        if (totalParsed != null && (Number.isNaN(totalParsed) || totalParsed < 0)) {
            toast("Tổng tiền không hợp lệ (phải >= 0).", "error");
            return;
        }
        const approveBtn = document.getElementById("hitl-btn-approve");
        const rejectBtn = document.getElementById("hitl-btn-reject");
        if (approveBtn) approveBtn.disabled = true;
        if (rejectBtn) rejectBtn.disabled = true;
        try {
            await apiFetch(`/api/admin/hitl/${id}/review`, {
                method: "POST",
                body: JSON.stringify({
                    decision,
                    corrected_seller_name: sellerVal || null,
                    corrected_total_cost: totalParsed,
                    review_note: noteVal || null,
                }),
            });
            toast(
                decision === "approved"
                    ? `Đã phê duyệt & cập nhật hóa đơn #${id}.`
                    : `Đã từ chối hóa đơn #${id}.`,
                decision === "approved" ? "success" : "info"
            );
            closeHitlReviewModal();
            loadAdminDashboard();
        } catch (err) {
            toast("Lỗi kiểm duyệt HITL: " + err.message, "error");
        } finally {
            if (approveBtn) approveBtn.disabled = false;
            if (rejectBtn) rejectBtn.disabled = false;
        }
    }

    async function bootExpenseModule() {
        try {
            const rawUser = localStorage.getItem(USER_KEY);
            if (rawUser && getToken()) {
                authUser = JSON.parse(rawUser);
                renderAuthHeader();
                const me = await apiFetch("/api/auth/me");
                setSession(getToken(), me.user);
            }
        } catch {
            setSession("", null);
        }
        renderAuthHeader();
        loadCategories();

        document.getElementById("tab-btn-studio")?.addEventListener("click", () => activateTab("studio"));
        document.getElementById("tab-btn-benchmarks")?.addEventListener("click", () => activateTab("benchmarks"));
        document.getElementById("tab-btn-expenses")?.addEventListener("click", () => activateTab("expenses"));
        document.getElementById("tab-btn-admin")?.addEventListener("click", () => activateTab("admin"));

        document.getElementById("btn-open-auth")?.addEventListener("click", () => openAuthModal("login"));
        document.getElementById("btn-close-auth")?.addEventListener("click", closeAuthModal);
        document.getElementById("btn-logout")?.addEventListener("click", () => {
            setSession("", null);
            activateTab("studio");
            toast("Đã đăng xuất.", "info");
        });
        document.getElementById("auth-toggle-mode-link")?.addEventListener("click", () => {
            const cur = document.getElementById("auth-form")?.dataset.mode || "login";
            toggleAuthMode(cur === "login" ? "register" : "login");
        });
        document.getElementById("auth-form")?.addEventListener("submit", handleAuthSubmit);

        function bindPasswordEye(btnId, inputId, eyeId, eyeOffId) {
            document.getElementById(btnId)?.addEventListener("click", () => {
                const inp = document.getElementById(inputId);
                if (!inp) return;
                const show = inp.type === "password";
                inp.type = show ? "text" : "password";
                document.getElementById(eyeId)?.classList.toggle("hidden", show);
                document.getElementById(eyeOffId)?.classList.toggle("hidden", !show);
            });
        }
        bindPasswordEye("btn-toggle-pw", "auth-password", "icon-pw-eye", "icon-pw-eye-off");
        bindPasswordEye("btn-toggle-pw-confirm", "auth-password-confirm", "icon-pwc-eye", "icon-pwc-eye-off");
        document.getElementById("auth-password")?.addEventListener("input", (e) => {
            const v = e.target.value || "";
            let score = 0;
            if (v.length >= 6) score++;
            if (v.length >= 10) score++;
            if (/[A-Z]/.test(v) && /[0-9]/.test(v)) score++;
            if (/[^A-Za-z0-9]/.test(v)) score++;
            const colors = ["bg-rose-500", "bg-amber-500", "bg-emerald-500", "bg-emerald-600"];
            const labels = ["Quá ngắn", "Trung bình", "Khá mạnh", "Mạnh"];
            for (let i = 1; i <= 4; i++) {
                const bar = document.getElementById(`pw-bar-${i}`);
                if (bar) {
                    bar.className = `h-1 rounded-full transition-colors ${i <= score ? colors[Math.max(0, score - 1)] : "bg-zinc-200"}`;
                }
            }
            const lbl = document.getElementById("pw-strength-label");
            if (lbl) lbl.textContent = v ? `Độ mạnh: ${labels[Math.max(0, score - 1)]}` : "Độ mạnh mật khẩu";
        });
        document.getElementById("auth-modal")?.addEventListener("click", (e) => {
            if (e.target && e.target.id === "auth-modal") closeAuthModal();
        });
        document.addEventListener("keydown", (e) => {
            if (e.key === "Escape") closeAuthModal();
        });

        document.getElementById("btn-save-expense")?.addEventListener("click", () => saveCurrentReceiptToExpenses(false));
        document.getElementById("btn-exp-refresh")?.addEventListener("click", loadExpenseDashboard);
        document.getElementById("btn-exp-clear-month")?.addEventListener("click", () => {
            const mEl = document.getElementById("exp-filter-month");
            if (mEl) mEl.value = "";
            loadExpenseDashboard();
        });
        document.getElementById("exp-filter-month")?.addEventListener("change", loadExpenseDashboard);
        document.getElementById("exp-filter-category")?.addEventListener("change", loadExpenseDashboard);
        let searchDebounce = null;
        document.getElementById("exp-filter-search")?.addEventListener("input", () => {
            clearTimeout(searchDebounce);
            searchDebounce = setTimeout(loadExpenseDashboard, 320);
        });
        document.getElementById("exp-filter-search")?.addEventListener("keydown", (e) => {
            if (e.key === "Enter") {
                e.preventDefault();
                clearTimeout(searchDebounce);
                loadExpenseDashboard();
            }
        });
        document.getElementById("budget-form")?.addEventListener("submit", handleSaveBudget);
        document.getElementById("btn-exp-export-excel")?.addEventListener("click", exportMonthlyExcel);

        document.getElementById("hitl-modal-close")?.addEventListener("click", closeHitlReviewModal);
        document.getElementById("hitl-btn-cancel")?.addEventListener("click", closeHitlReviewModal);
        document.getElementById("hitl-btn-approve")?.addEventListener("click", () => submitHitlReview("approved"));
        document.getElementById("hitl-btn-reject")?.addEventListener("click", () => submitHitlReview("rejected"));
        document.getElementById("hitl-review-modal")?.addEventListener("click", (e) => {
            if (e.target && e.target.id === "hitl-review-modal") closeHitlReviewModal();
        });
    }

    window.addEventListener("DOMContentLoaded", bootExpenseModule);
})();
