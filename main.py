
from research_workflow import run_research

def main():

    topic = input("Enter research topic: ")

    print("\nStarting multi-agent research...\n")

    result = run_research(topic)

    print("\nFINAL RESEARCH REPORT\n")

    print(result["report"])

    with open("research_report.md", "w", encoding="utf-8") as f:
        f.write(result["report"])

    print("\nReport saved successfully!")

if __name__ == "__main__":
    main()
