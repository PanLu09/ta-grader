// Progress page: show which stage is running, then open the review when grading is done.
const progress = document.querySelector("[data-progress-url]");
if (progress) {
  const barBox = progress.querySelector(".bar");
  const bar = barBox.querySelector("span");
  const count = progress.querySelector(".count");
  const elapsed = progress.querySelector(".elapsed");
  const stages = [...progress.querySelectorAll("[data-stage]")];
  const order = stages.map((li) => li.dataset.stage);
  const clock = (seconds) => `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
  const messages = {
    screen: (d) => `Checking all ${d.total} answers for instructions to the grader`,
    plan: (d) => `Reading the answers and grouping them`,
    grade: (d) => `Graded ${d.graded} of ${d.total} answers`,
    recheck: () => "Re-checking scores that disagree with their group",
    sort: () => "Sorting the answers for your review",
  };
  // Use the stage the server reports; if it is missing (for example an older server process),
  // infer it from the counts so the page never stays on the first stage.
  const inferStage = (data) => {
    if (order.includes(data.stage)) return data.stage;
    if (!data.graded) return order[0];
    return data.graded < data.total ? "grade" : "recheck";
  };
  const show = (data) => {
    const current = inferStage(data);
    const index = order.indexOf(current);
    stages.forEach((li, i) => {
      li.classList.toggle("done", i < index);
      li.classList.toggle("current", i === index);
    });
    count.textContent = messages[current](data);
    if (current === "grade" && data.total) {
      barBox.classList.remove("indeterminate");
      bar.style.width = `${(100 * data.graded) / data.total}%`;
    } else if (current === "plan" || current === "screen") {
      barBox.classList.add("indeterminate");
      bar.style.width = "";
    } else {
      barBox.classList.remove("indeterminate");
      bar.style.width = "100%";
    }
    if (data.elapsed != null) elapsed.textContent = `started ${clock(data.elapsed)} ago`;
  };
  const tick = async () => {
    try {
      const response = await fetch(progress.dataset.progressUrl);
      const data = await response.json();
      if (data.error || data.status === "failed") {
        progress.classList.add("stopped");
        count.textContent = "Grading stopped" + (data.error ? ": " + data.error : ".");
        return;
      }
      if (data.status === "awaiting_approval") {
        window.location.reload();
        return;
      }
      show(data);
    } catch (error) {
      /* keep polling */
    }
    setTimeout(tick, 2000);
  };
  tick();
}

// Add-a-question form: add and remove rubric points, and show whether they add up.
const pointList = document.querySelector("[data-points]");
const sum = document.querySelector("[data-sum]");
const updateSum = () => {
  if (!sum) return;
  let total = 0;
  document.querySelectorAll("input[name=point_points]").forEach((input) => {
    const value = parseFloat(input.value);
    if (!Number.isNaN(value)) total += value;
  });
  const max = parseFloat(document.querySelector("input[name=max_score]").value);
  sum.textContent = `Points add up to ${total} of ${Number.isNaN(max) ? "?" : max}`;
  sum.classList.toggle("mismatch", !Number.isNaN(max) && Math.abs(total - max) > 1e-9);
};
const renumber = () => {
  document.querySelectorAll(".point-row .pnum").forEach((el, i) => { el.textContent = `P${i + 1}`; });
  updateSum();
};
document.addEventListener("click", (event) => {
  if (event.target.closest("[data-add-point]") && pointList) {
    const row = pointList.querySelector(".point-row").cloneNode(true);
    row.querySelectorAll("input").forEach((input) => { input.value = ""; });
    pointList.appendChild(row);
    renumber();
    row.querySelector("input").focus();
  }
  const remove = event.target.closest("[data-remove-point]");
  if (remove && document.querySelectorAll(".point-row").length > 1) {
    remove.closest(".point-row").remove();
    renumber();
  }
});
document.addEventListener("input", (event) => {
  if (event.target.matches("input[name=point_points], input[name=max_score]")) updateSum();
});
updateSum();

// A form marked data-once can only be sent once: the button is disabled as soon as it is clicked.
// Listening on the document also covers forms inside a card loaded into the dialog later.
document.addEventListener("submit", (event) => {
  const form = event.target.closest("form[data-once]");
  if (!form) return;
  const button = form.querySelector("button");
  button.disabled = true;
  button.textContent = "Starting…";
});

// Review page, piles: clicking a card opens the full answer in a dialog; arrow keys move through the
// cards of the page while the dialog is open. Without JavaScript the card link opens the answer's page.
const dialog = document.querySelector("[data-card-dialog]");
const cards = [...document.querySelectorAll("a[data-card-url]")];
let openIndex = -1;
const openCard = async (index) => {
  if (!dialog || index < 0 || index >= cards.length) return;
  openIndex = index;
  const body = dialog.querySelector("[data-dialog-body]");
  try {
    const response = await fetch(cards[index].dataset.cardUrl);
    body.innerHTML = await response.text();  // server-rendered card; student text is escaped on the server
  } catch (error) {
    body.textContent = "Could not load this answer. Open it from the circles at the top instead.";
  }
  cards.forEach((card, i) => card.closest(".slip").classList.toggle("opened", i === index));
  if (!dialog.open) dialog.showModal();
  dialog.scrollTop = 0;
};
cards.forEach((card, i) => {
  card.addEventListener("click", (event) => {
    if (event.metaKey || event.ctrlKey || event.shiftKey) return;  // open in a new tab as usual
    event.preventDefault();
    openCard(i);
  });
});
if (dialog) {
  dialog.querySelector("[data-dialog-close]").addEventListener("click", () => dialog.close());
  dialog.addEventListener("close", () => cards.forEach((card) => card.closest(".slip").classList.remove("opened")));
  dialog.addEventListener("click", (event) => { if (event.target === dialog) dialog.close(); });  // backdrop
  const target = window.location.hash.startsWith("#card-") ? cards.findIndex((c) => `#${c.id}` === window.location.hash) : -1;
  if (target >= 0) openCard(target);
}

// Review page: arrow keys move to the previous or next page (or card, in the dialog), except while typing.
document.addEventListener("keydown", (event) => {
  if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
  if (event.target.closest("input, textarea, select, [contenteditable]")) return;
  if (dialog && dialog.open) {
    if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
      event.preventDefault();
      openCard(openIndex + (event.key === "ArrowRight" ? 1 : -1));
    }
    return;
  }
  const link = document.querySelector(`.stepper a[data-key="${event.key}"]`);
  if (link) {
    event.preventDefault();
    window.location.href = link.href;
  }
});

// Review page: a link to a precedent opens the precedent list.
const openPrecedent = () => {
  if (!window.location.hash.startsWith("#precedent-")) return;
  const cardDialog = document.querySelector("[data-card-dialog]");
  if (cardDialog && cardDialog.open) cardDialog.close();  // the list is behind the dialog
  const list = document.querySelector("#precedents");
  if (list) list.open = true;
};
window.addEventListener("hashchange", openPrecedent);
openPrecedent();

// Review page: while answers are being graded again, poll the locks; reload when they are released.
// If the TA is in the middle of changing a score, do not reload: show a button instead.
const busyLine = document.querySelector("[data-locks-url]");
if (busyLine) {
  // Reload without the one-time message in the address, so it is not shown again.
  const fresh = () => {
    const url = new URL(window.location.href);
    url.searchParams.delete("msg");
    url.searchParams.delete("err");
    window.location.replace(url);
  };
  const text = busyLine.querySelector("[data-busy-text]");
  const poll = async () => {
    try {
      const response = await fetch(busyLine.dataset.locksUrl);
      const data = await response.json();
      if (!data.busy.length) {
        const editing = document.querySelector("details.change[open] textarea");
        if (editing && editing.value.trim()) {
          busyLine.classList.add("finished");
          text.innerHTML = "";
          text.append("Grading again finished. ");
          const reload = document.createElement("button");
          reload.className = "btn";
          reload.textContent = "Show the new scores";
          reload.addEventListener("click", () => fresh());
          text.append(reload);
          return;
        }
        fresh();
        return;
      }
    } catch (error) {
      /* keep polling */
    }
    setTimeout(poll, 2000);
  };
  setTimeout(poll, 2000);
}
