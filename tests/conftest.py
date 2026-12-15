import textwrap
from pathlib import Path

import pytest

APEX = textwrap.dedent("""\
    /**
     * Calculates broker commissions for closed-won Opportunities.
     */
    public with sharing class CommissionService {
        private static final Decimal DEFAULT_RATE = 0.05; // 5% { not a brace }

        @AuraEnabled(cacheable=true)
        public static Decimal calculate(Id opportunityId) {
            Opportunity opp = [SELECT Amount, Broker__c FROM Opportunity WHERE Id = :opportunityId];
            if (opp.Amount == null) {
                return 0;
            }
            return opp.Amount * rateFor(opp.Broker__c);
        }

        /* Looks up the broker's override rate, falling back to the default. */
        private static Decimal rateFor(Id brokerId) {
            String note = 'braces in strings } { are ignored';
            List<Broker__c> b = [SELECT Commission_Rate__c FROM Broker__c WHERE Id = :brokerId];
            return b.isEmpty() || b[0].Commission_Rate__c == null ? DEFAULT_RATE : b[0].Commission_Rate__c;
        }

        public class CommissionException extends Exception {}
    }
    """)

FIELD = textwrap.dedent("""\
    <?xml version="1.0" encoding="UTF-8"?>
    <CustomField xmlns="http://soap.sforce.com/2006/04/metadata">
        <fullName>Commission_Rate__c</fullName>
        <description>Override commission rate paid to this broker.</description>
        <label>Commission Rate</label>
        <precision>5</precision>
        <scale>4</scale>
        <type>Percent</type>
    </CustomField>
    """)

LWC = textwrap.dedent("""\
    import { LightningElement, api, wire } from 'lwc';
    import calculate from '@salesforce/apex/CommissionService.calculate';
    export default class CommissionBadge extends LightningElement {
        @api recordId;
        @wire(calculate, { opportunityId: '$recordId' }) commission;
    }
    """)

README = "# Sales Cloud\n\nDeploy with sf project deploy start.\n\n## Commissions\n\nSee CommissionService.\n"


@pytest.fixture
def sfdx_repo(tmp_path: Path) -> Path:
    base = tmp_path / "force-app" / "main" / "default"
    files = {
        base / "classes" / "CommissionService.cls": APEX,
        base / "classes" / "CommissionService.cls-meta.xml": "<ApexClass/>",
        base / "objects" / "Broker__c" / "fields" / "Commission_Rate__c.field-meta.xml": FIELD,
        base / "lwc" / "commissionBadge" / "commissionBadge.js": LWC,
        base / "profiles" / "Admin.profile-meta.xml": "<Profile/>",
        tmp_path / "README.md": README,
    }
    for path, body in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
    return tmp_path
