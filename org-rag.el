;;; org-rag.el --- Thin Emacs wrapper around the org-rag CLI -*- lexical-binding: t; -*-

;; Author: Pablo Vena
;; Version: 0.1.0
;; Package-Requires: ((emacs "27.1"))
;; Keywords: org, search, rag
;; URL: https://github.com/anevolbap/org-rag

;;; Commentary:

;; Display-only wrapper: shells out to the `org-rag' CLI and renders the
;; output in a dedicated org buffer.  File paths in the results become
;; clickable [[file:...]] links back to the source notes (Emacs opens
;; markdown notes through file links too, so this covers every backend).
;;
;; Commands: `org-rag-query', `org-rag-ask', `org-rag-agent'.

;;; Code:

(require 'org)

(defgroup org-rag nil
  "Graph-aware retrieval over a notes vault."
  :group 'org)

(defcustom org-rag-executable "org-rag"
  "Path to the org-rag command line tool."
  :type 'string)

(defcustom org-rag-vault nil
  "Vault directory passed as --vault.  Nil lets the CLI resolve it."
  :type '(choice (const :tag "CLI default" nil) directory))

(defconst org-rag--buffer "*org-rag*")

(defvar org-rag--vault-cache nil
  "Vault path as resolved by the CLI; computed once per session.")

(defun org-rag--executable ()
  "`org-rag-executable' with ~ expanded; bare names stay PATH lookups."
  (if (string-match-p "/" org-rag-executable)
      (expand-file-name org-rag-executable)
    org-rag-executable))

(defun org-rag--resolved-vault ()
  "The vault directory: `org-rag-vault', or what the CLI config resolves."
  (or org-rag-vault
      org-rag--vault-cache
      (setq org-rag--vault-cache
            (with-temp-buffer
              (call-process (org-rag--executable) nil t nil "config")
              (goto-char (point-min))
              (when (re-search-forward "^vault_path = \\(.+\\)$" nil t)
                (match-string 1))))))

(defun org-rag--run (subcommand question &rest extra-args)
  "Run org-rag SUBCOMMAND on QUESTION with EXTRA-ARGS; show the result."
  (let* ((args (append (list subcommand question)
                       (when org-rag-vault
                         (list "--vault" (expand-file-name org-rag-vault)))
                       extra-args))
         (vault (or (org-rag--resolved-vault) ""))
         (buffer (get-buffer-create org-rag--buffer)))
    (with-current-buffer buffer
      (let ((inhibit-read-only t))
        (erase-buffer)
        (org-mode)
        (insert (format "#+title: org-rag %s\n\n* %s\n\n" subcommand question))
        (insert (with-temp-buffer
                  (apply #'call-process (org-rag--executable) nil t nil args)
                  (buffer-string)))
        (org-rag--linkify vault)
        (goto-char (point-min)))
      (view-mode 1))
    (pop-to-buffer buffer)))

(defun org-rag--linkify (vault)
  "Turn result locations like (path/to/note.org :: Heading) into file links.
Paths are vault-relative; VAULT (may be empty) prefixes them."
  (goto-char (point-min))
  (while (re-search-forward
          "(\\([^() \n]+\\.\\(?:org\\|md\\|markdown\\)\\)\\( :: [^()\n]+\\)?)"
          nil t)
    (let* ((path (match-string 1))
           (suffix (or (match-string 2) ""))
           (full (if (string-empty-p vault)
                     path
                   (expand-file-name path vault))))
      (replace-match (format "([[file:%s][%s]]%s)" full path suffix) t t))))

;;;###autoload
(defun org-rag-query (question)
  "Semantic + graph search for QUESTION over the vault.  No LLM."
  (interactive "sorg-rag query: ")
  (org-rag--run "query" question))

;;;###autoload
(defun org-rag-ask (question)
  "Ask QUESTION; answer synthesized by a local LLM from retrieved notes."
  (interactive "sorg-rag ask: ")
  (org-rag--run "ask" question))

;;;###autoload
(defun org-rag-agent (question)
  "Answer QUESTION via adaptive multi-hop traversal of the note graph."
  (interactive "sorg-rag agent: ")
  (org-rag--run "agent" question))

(provide 'org-rag)
;;; org-rag.el ends here
