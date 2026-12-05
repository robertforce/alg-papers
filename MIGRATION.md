# 换机器迁移指引

> **用途**：换到新机器后，在生成式推荐目录下把本文件全文发给新机器的 Agent，它即可恢复本仓库的三层防御。
> 第 1、2 层（规则文件）随本仓库/项目目录自动迁移；第 3 层（pre-commit hook）位于 `.git/hooks/`，不随仓库迁移，需按第 4 条重建。

## 给 Agent 的指令（按顺序执行）

1. 唯一规则源是 `papers/AGENTS.md`（仓库结构、公式格式、git 规则都在其中），开工前先完整读它；`papers/` 本身即 git 仓库根（上级目录不在仓库内），远程 `git@github.com:robertforce/alg-papers.git`，主分支 `main`。
2. 任何 git 操作（add / commit / push / 分支 / 远程）的第一步固定执行 `git -C <papers仓库根> status --short --branch` 原地验证仓库归属、分支与远程状态，之后再决定后续动作。不得从会话工作目录推断仓库位置（git 只向上查找 `.git`，看不到下层 `papers/` 仓库）。若报 `fatal: not a git repository`，先读 `papers/AGENTS.md` 的 git 规则，不要向外全盘搜索其他仓库。
3. 提交前检查暂存清单（`git diff --cached --stat`）：只提交文档、配图等交付物；垃圾/临时文件一律不入库。
4. 本地 pre-commit hook 不随仓库迁移，先重建：把下面脚本写入 `papers/.git/hooks/pre-commit` 并 `chmod +x`，然后用一个名为 `foo.txt~` 的测试文件走一遍 `git add` + `git commit`，确认它被拒绝且报错指向 `papers/AGENTS.md`，测完删除测试文件并还原暂存区：

   ```sh
   #!/bin/sh
   # 拦截垃圾/临时文件入库（papers/AGENTS.md「暂存清单」规则的机械化子集）
   # 本地 hook，不入库；换机器需重建。规则本体见 papers/AGENTS.md。
   junk='(^|/)\.DS_Store$|(^|/)\._|(^|/)Thumbs\.db$|(^|/)desktop\.ini$|\.(swp|swo)$|~$'
   files=$(git diff --cached --name-only)
   bad=$(printf '%s\n' "$files" | grep -E "$junk")
   if [ -n "$bad" ]; then
     echo "pre-commit: 拒绝提交垃圾/临时文件：" >&2
     printf '%s\n' "$bad" | sed 's/^/  - /' >&2
     echo "请 git restore --staged <文件> 后重试；规则见 papers/AGENTS.md「生成内容存放位置」。" >&2
     exit 1
   fi
   exit 0
   ```

## 附：外层目录 AGENTS.md 内容（在新机器的项目根目录核对/重建）

`papers/` 是 git 仓库根，其上级目录（生成式推荐/）中的 `AGENTS.md` 不在仓库内、不随 clone 迁移：

- 整目录拷贝迁移时：该文件随目录带来，核对内容与下文一致即可；
- 只 clone `papers/` 仓库时：在 `papers/` 的上级目录按下面内容原样重建该文件（文件名 `AGENTS.md`）。

````markdown
# 项目规则

本项目的规则文件统一维护在 [`papers/AGENTS.md`](papers/AGENTS.md)。在本项目内进行任何工作前，先阅读并遵守该文件，规则更新也只维护 `papers/AGENTS.md` 一处。

## Git 仓库（速览）

- `papers/` 本身即 git 仓库（上级项目根目录不在仓库内）。任何 git 操作（add / commit / push）前先读 [`papers/AGENTS.md`](papers/AGENTS.md) 的 git 规则并以其为准：第一步用 `git -C papers status --short --branch` 原地验证，不要在项目根目录直接跑 git 命令。

## 生成内容存放位置（速览）

- 所有生成的内容统一放在 `papers/` 目录下，不在项目根目录或其他位置散落新文件。
- 技术概念解析（通用技术主题的讲解文档）→ `papers/technical-concepts/`，配图等静态资源 → `papers/technical-concepts/assets/`（可按主题建子目录）。
- 论文解析（针对某篇论文的翻译、解读、阅读记录等产出）→ `papers/` 下对应的单篇论文目录（`<论文简称+arXiv编号>/`）。

完整规则（仓库目录结构、Markdown 公式格式、技术概念解析归档等）以 [`papers/AGENTS.md`](papers/AGENTS.md) 为准。
````
