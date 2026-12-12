const finalReportQuery = `
    query {
        final_report(run_id: "${run_id}") {
            data
        }
    }
`;
console.log(finalReportQuery);

fetch("/graphql", {
    method: "POST",
    headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
    },
    body: JSON.stringify({ query: finalReportQuery }),
})
    .then((response) => response.json())
    .then((obj) => {
        console.log(obj);

        const finalReport = obj.data?.final_report;
        const finalReportSection =
            document.getElementById("finalReportSection");

        const values = finalReport?.data ? JSON5.parse(finalReport.data) : {};
        const entries = Object.entries(values ?? {});
        if (!entries.length) {
            console.log(`Final report not found for run_id '${run_id}'`);
            finalReportSection.textContent = "No final report found!";
            return;
        }
        finalReportSection.replaceChildren();
        for (const [key, value] of entries) {
            const row = document.createElement("div");
            row.className = "mb-4 break-words";
            const label = document.createElement("strong");
            label.textContent = key + ":";
            const text = typeof value === "string" ? value : JSON5.stringify(value);
            row.append(label, " " + text);
            finalReportSection.appendChild(row);
        }
    })
    .catch((error) => {
        console.error("Error fetching final_report:", error);
    });
